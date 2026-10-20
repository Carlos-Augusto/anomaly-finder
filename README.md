# Session Behavioral Anomaly Detection System

An unsupervised deep learning anomaly detection system for multi-dimensional session behavioral analysis across
application, IAM, API gateway, and network proxy workloads.

---

## Key Highlights

- **Unsupervised Learning:** Autoencoder trained exclusively on normal behavioral sessions (no labeled attack data
  needed).
- **Symmetric Architecture:** Input (11) -> 32 -> 16 -> Latent (6) -> 16 -> 32 -> Output (11).
- **Linear Output:** Unbounded linear output ensures extreme outliers produce severe reconstruction errors.
- **Feature Preprocessing:** Cyclic sine/cosine encoding for `Hour` and `Day of Week`; `log(1+x)` compression for
  `Geolocation Distance`.
- **Model Segregation:** Separate models for Standard (`model_standard.pt`) and Privileged (`model_privileged.pt`)
  users.
- **Dynamic Thresholding:** Calibrated at 99th percentile of validation reconstruction errors.
- **Explainability & MDR Compliance:** Per-feature reconstruction error attribution ranking root cause signals.
- **ONNX Deployment:** Exportable to ONNX for JVM microservice execution with sub-100ms latency.

---

## Documentation

Comprehensive documentation is organized in the [`docs/`](docs/) directory:

| Document                                                                                              | Description                                                                                                    |
|-------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------|
| [**Quickstart Guide**](docs/quickstart.md)                                                            | Installation, pipeline execution, CLI usage, REST API launch, and testing instructions.                        |
| [**Architecture & System Design**](docs/architecture.md)                                              | Complete system architecture, autoencoder design rationale, and decision traceability matrix (ADR-000–010).    |
| [**Applications: Keycloak & IAM**](docs/applications/keycloak-iam.md)                                 | Concrete integration guide for Keycloak, enterprise IAM brokers, and proxy telemetry mapping.                  |
| [**Feature Engineering & Standardization**](docs/concepts/feature-engineering-and-standardization.md) | Mathematical and operational guide to cyclic time encoding, log compression, and StandardScaler normalization. |
| [**Dying ReLU Mitigation**](docs/concepts/dying-relu-prevention.md)                                   | Analysis of neuron viability, network stability, and gradient flow safeguards.                                 |
| [**Technical Whitepaper / Article**](docs/articles/maximizing-identity-security-deep-autoencoders.md) | Deep dive article on maximizing IAM security with behavioral autoencoders.                                     |
| [**Architectural Decision Records (ADRs)**](docs/adr/)                                                | Formal ADR records (ADR-000 Python Stack, ADR 1–9, and ADR-010 Feature Definitions).                           |
| [**REST API Documentation**](docs/api.md)                                                             | FastAPI endpoint reference, request/response schemas, explainability payloads, and `curl` examples.            |
| [**Admin CLI Guide**](docs/cli.md)                                                                    | Command-line interface usage, scoring options, terminal reports, and JSON output formats.                      |
| [**Interactive Notebooks**](notebooks/)                                                               | Jupyter walkthroughs for EDA (`01_exploration`), training (`02_training`), and dashboarding (`03_dashboard`).  |

---

## Project Layout

- `src/anomaly_finder/` — Core package containing `ml/` (autoencoder, preprocessing, training, inference), `api/`
  (FastAPI REST service), `cli/` (Admin CLI tool), and `config.py` (shared configuration).
- `scripts/` — Operational and one-off execution tasks (`train_model.py`, `train_privileged.py`, `export_onnx.py`).
- `models/` — Serialized PyTorch checkpoints (`.pt`), ONNX graphs (`.onnx`), and preprocessor scalers (`.pkl`).
- `notebooks/` — Interactive Jupyter walkthroughs for data exploration, model training, and dashboarding.
- `outputs/` — Generated training loss curves, threshold calibration reports, and audit logs.
- `docs/` — System architecture documentation, application guides (`docs/applications/`), REST/CLI guides, and formal
  ADRs (`docs/adr/`).
- `tests/` — Pytest unit and integration test suite organized in `tests/ml/`, `tests/api/`, and `tests/cli/`.

> For the complete annotated file-by-file breakdown, see
>
the [Repository & Directory Structure in docs/architecture.md](docs/architecture.md#4-repository--directory-structure).

---

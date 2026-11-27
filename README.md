# User Session Anomaly Detection

An unsupervised deep learning system that detects anomalies in user sessions.

---

## Key Highlights

- **Unsupervised Learning:** Autoencoder trained exclusively on normal behavioral sessions (no labeled attack data
  needed).
- **Symmetric Architecture:** Input (11) -> 32 -> 16 -> Latent (6) -> 16 -> 32 -> Output (11).
- **Linear Output:** Unbounded linear output lets extreme outliers produce large reconstruction errors.
- **Feature Preprocessing:** Cyclic sine/cosine encoding for `Hour` and `Day of Week`; `log(1+x)` compression for
  `Geolocation Distance`.
- **Model Segregation:** Separate models for Standard (`model_standard.pt`) and Privileged (`model_privileged.pt`)
  users.
- **Dynamic Thresholding:** Calibrated at 99th percentile of validation reconstruction errors.
- **Explainability:** Per-feature reconstruction error attribution ranking root-cause signals.
- **ONNX Export:** Models can be exported to ONNX and run on the JVM.

---

## Documentation

Documentation is in the [`docs/`](docs/) directory:

| Document                                                                                              | Description                                                                                                    |
|-------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------------------|
| [**Quickstart Guide**](docs/quickstart.md)                                                            | Installation, pipeline execution, CLI usage, REST API launch, and testing instructions.                        |
| [**Architecture & System Design**](docs/architecture.md)                                              | System architecture, autoencoder design rationale, and traceability matrix of ADRs (ADR-000 to ADR-011).    |
| [**Feature Engineering & Standardization**](docs/concepts/feature-engineering-and-standardization.md) | Guide to cyclic time encoding, log compression, and StandardScaler normalization. |
| [**Dying ReLU Mitigation**](docs/concepts/dying-relu-prevention.md)                                   | Analysis of neuron viability, network stability, and gradient flow safeguards.                                 |
| [**Article**](docs/articles/user-session-anomaly-detection-autoencoders.md) | Article on detecting unusual user sessions with autoencoders.                                     |
| [**ADRs**](docs/adr/)                                                | Records (ADR-000 Python Stack, ADR-001 to ADR-009, ADR-010 Feature Definitions, and ADR-011 Project Scope).                           |
| [**REST API Documentation**](docs/api.md)                                                             | FastAPI endpoint reference, request/response schemas, explainability payloads, and `curl` examples.            |
| [**Admin CLI Guide**](docs/cli.md)                                                                    | Command-line interface usage, scoring options, terminal reports, and JSON output formats.                      |
| [**Glossary**](docs/glossary.md) | Definitions of the acronyms used in this repository. |
| [**Interactive Notebooks**](notebooks/)                                                               | Jupyter walkthroughs for EDA (`01_exploration`), training (`02_training`), and dashboarding (`03_dashboard`).  |

---

## License

Copyright (C) 2026 Carlos Augusto Sanchez Sanchez. This project is licensed under the GNU Affero General Public
License v3.0 or later. See [LICENSE](LICENSE).

Anyone who runs a modified version of this program as a network service must offer the source code of that modified
version to the users of that service, as required by section 13 of the license.

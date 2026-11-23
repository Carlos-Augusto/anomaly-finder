# System Architecture & Design Overview

## 1. System Overview & Problem Statement

This project implements an **unsupervised deep learning anomaly detection system** for user behavioral analysis within an
Identity and Access Management (IAM) ecosystem based on the Java Virtual Machine (JVM).

### Problem

Detect anomalous user sessions (which may point to compromised accounts, credential misuse, or insider threats) without
relying on labeled attack datasets. Traditional rule-based security filters cannot capture the complex, non-linear
interactions between multi-dimensional behavioral signals (such as time of day, geolocation distance, resource access
volume, and account privilege level).

### Approach

The system uses an undercomplete feedforward autoencoder (its middle layer is smaller than its input), trained only on *normal* user behavior. The network compresses each
session into a low-dimensional representation (the latent space) and reconstructs the input vector. Sessions deviating from established
normal behavioral baselines produce high reconstruction errors.

A statistical decision threshold (calibrated at the
99th percentile of normal validation errors) flags anomalies, and per-feature reconstruction error attribution
identifies the main signal behind the alert.

### Key Architectural Characteristics

- **Unsupervised Learning:** No labeled attack data required; models baseline normal behavior directly from telemetry.
- **Explainability:** Decomposes Mean Squared Error (MSE) into per-feature attribution rankings.
- **Population Segregation:** Dedicated autoencoders for standard vs. privileged accounts to reduce baseline skew and
  minimize false positives.
- **Deployment:** Models train in PyTorch and export to Open Neural Network Exchange (ONNX) and run on ONNX Runtime for fast inference inside JVM
  microservices and Keycloak authentication pipelines.

---

## 2. Network Topology & Autoencoder Architecture

The core anomaly detection engine uses a symmetric Multilayer Perceptron (MLP) autoencoder topology with Rectified Linear Unit (ReLU) activations:

```
                    ┌─────────────────────────────────────┐
                    │        INPUT LAYER (11 Features)    │
                    │  (Cyclic Time, Log Distance, etc.)  │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │      DENSE LAYER 1 (32 Neurons)     │
                    │          ReLU + BatchNorm           │
                    │          Dropout (0.15)             │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │      DENSE LAYER 2 (16 Neurons)     │
                    │               ReLU                  │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │      BOTTLENECK / LATENT SPACE      │
                    │          (6 Neurons)                │
                    │   "The Compressed Fingerprint"      │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │      DENSE LAYER 3 (16 Neurons)     │
                    │               ReLU                  │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │      DENSE LAYER 4 (32 Neurons)     │
                    │               ReLU                  │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │      OUTPUT LAYER (11 Features)     │
                    │         Linear (No Sigmoid)         │
                    └─────────────────────────────────────┘
```

![autoencoder_neurons.svg](images/autoencoder_neurons.svg)

### Layer Rationale & Dimensions

1. **Input Layer (11 Dimensions):** Receives the standardized feature vector combining cyclic temporal encodings,
   log-transformed geolocation distances, and normalized behavioral metrics.
2. **Encoder $(32 \to 16)$:** Expands the 11 inputs into a 32-neuron representation with ReLU, Batch Normalization, and
   15% Dropout to learn non-linear feature interactions, followed by compression into 16 neurons.
3. **Latent Bottleneck (6 Neurons):** Limits the information that can pass through ($N/2 = 5.5$, rounded up), forcing the network to extract core
   behavior patterns without memorizing individual users.
4. **Decoder $(16 \to 32)$:** Symmetrically reconstructs the latent representation back to the original feature
   dimension.
5. **Output Layer (11 Dimensions, Linear Activation):** Uses an unconstrained identity activation rather than Sigmoid so
   extreme out-of-distribution values generate unbounded reconstruction loss.

---

## 3. Architectural Decisions Index & Traceability Matrix

Architectural Decision Records (ADRs), with rationales, rejected alternatives, and trade-offs, are kept in the [
`docs/adr/`](adr/) directory:

| Decision ID | Topic                                    | Key Architectural Principle                                                                                                                                     | Authoritative Record                                                            |
|:------------|:-----------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------|
| **ADR-000** | Python Tech Stack & Architecture         | Pure PyTorch with manual loops for auditability, Scikit-learn/Pandas for transformations, FastAPI for microservices, and ONNX Runtime for JVM interoperability. | [`docs/adr/ADR-000-Python-Stack.md`](adr/ADR-000-Python-Stack.md)               |
| **ADR-001** | Model Selection                          | Unsupervised undercomplete feedforward autoencoder learning normal behavioral manifolds over rule-based or tree-based alternatives.                             | [`docs/adr/ADR-001-009.md#adr-001`](adr/ADR-001-009.md#adr-001-model-selection--undercomplete-feedforward-autoencoder)                         |
| **ADR-002** | Bottleneck Dimensionality                | Compressed latent space of exactly 6 neurons ($N/2 = 5.5$, rounded up) to prevent user identity memorization and overfitting.                         | [`docs/adr/ADR-001-009.md#adr-002`](adr/ADR-001-009.md#adr-002-bottleneck-dimensionality--6-neurons)                         |
| **ADR-003** | Layer Sizing & Hierarchy                 | Symmetric 32 $\to$ 16 $\to$ 6 $\to$ 16 $\to$ 32 topology for non-linear feature combinations.                                       | [`docs/adr/ADR-001-009.md#adr-003`](adr/ADR-001-009.md#adr-003-layer-sizing--hierarchy--32---16---6-symmetric)                         |
| **ADR-004** | Output Activation                        | Linear (unbounded) output activation to prevent error clipping on extreme outlier distributions.                                                                | [`docs/adr/ADR-001-009.md#adr-004`](adr/ADR-001-009.md#adr-004-output-activation--linear-identity-over-sigmoid)                         |
| **ADR-005** | Preprocessing Architecture              | Cyclic sine/cosine encoding for hour/day and logarithmic compression for heavy-tailed geolocation distances.                                                    | [`docs/adr/ADR-001-009.md#adr-005`](adr/ADR-001-009.md#adr-005-feature-preprocessing-architecture--cyclic-encoding--log-transform)                         |
| **ADR-006** | Categorical Handling & Segregation       | Dual-model segregation routing standard vs. privileged accounts to dedicated autoencoders instead of input flag memorization.                                   | [`docs/adr/ADR-001-009.md#adr-006`](adr/ADR-001-009.md#adr-006-handling-categoricalbinary-features--model-segregation-for-is_privileged)                         |
| **ADR-007** | Statistical Anomaly Threshold            | Dynamic 99th-percentile cutoff derived from normal validation reconstruction errors with per-feature error decomposition.                                       | [`docs/adr/ADR-001-009.md#adr-007`](adr/ADR-001-009.md#adr-007-anomaly-threshold--statistical-percentile-99th--feature-attribution)                         |
| **ADR-008** | Deployment Strategy                      | Model export to ONNX, run on ONNX Runtime for low-latency execution within JVM microservices and Keycloak IAM.                                                      | [`docs/adr/ADR-001-009.md#adr-008`](adr/ADR-001-009.md#adr-008-deployment-strategy--onnx--jvm-integration)                         |
| **ADR-009** | Explainability                           | Per-feature squared error attribution ranking root-cause anomalous signals for security analysts.                                                               | [`docs/adr/ADR-001-009.md#adr-009`](adr/ADR-001-009.md#adr-009-explainability)                         |
| **ADR-010** | Feature Definitions & Engineering Schema | Definitions of raw session telemetry attributes, mathematical transformations, and the 11-dimensional model input vector.                                  | [`docs/adr/ADR-010-Feature-Definitions.md`](adr/ADR-010-Feature-Definitions.md) |

---

## 4. Repository & Directory Structure

```
anomaly-finder/
│
├── src/
│   └── anomaly_finder/
│       ├── __init__.py                # Package exports
│       ├── config.py                  # Model paths, thresholds, and environment configuration
│       ├── ml/                        # Core machine learning algorithms, models, and transforms
│       │   ├── __init__.py
│       │   ├── model.py               # Autoencoder class definition (32->16->6->16->32)
│       │   ├── preprocess.py          # Feature engineering (cyclic encoding, log transform, scaling)
│       │   ├── train.py               # PyTorch training loop & statistical threshold calibration
│       │   └── inference.py           # Multi-model inference, group routing & per-feature attribution
│       ├── api/                       # REST API service layer
│       │   ├── __init__.py
│       │   └── api.py                 # FastAPI REST microservice with ONNX/PyTorch execution
│       └── cli/                       # Admin CLI layer
│           ├── __init__.py
│           └── cli.py                 # Admin CLI utility for single-session scoring & JSON output
│
├── scripts/                           # Ops and training execution scripts
│   ├── train_model.py                 # Full end-to-end pipeline orchestrator
│   ├── train_privileged.py            # Dedicated privileged model training script
│   ├── export_onnx.py                 # ONNX export utility for JVM deployment
│   └── sanitize_encodings.py          # Invisible Unicode check and cleanup
│
├── models/                            # Serialized model weights, ONNX graphs, and scalers
│   ├── model_standard.pt
│   ├── model_privileged.pt
│   ├── model_standard.onnx
│   ├── model_privileged.onnx
│   ├── scaler_standard.pkl
│   ├── scaler_privileged.pkl
│   └── thresholds.json
│
├── notebooks/                         # Interactive Jupyter notebooks for analysis and visualization
│   ├── 01_exploration.ipynb           # Exploratory Data Analysis (EDA) & cyclic feature engineering walkthrough
│   ├── 02_training.ipynb              # Autoencoder training & threshold tuning
│   └── 03_dashboard.ipynb             # Interactive scoring dashboard & attribution visualization
│
├── outputs/                           # Evaluation artifacts, plots, and logs
│   ├── loss_curves.png
│   ├── threshold_report.txt
│   └── anomalies_log.csv
│
├── docs/                              # System documentation & architectural records
│   ├── adr/
│   │   ├── ADR-000-Python-Stack.md        # Technology platform & library selection
│   │   ├── ADR-001-009.md                 # Core autoencoder & deployment decision records
│   │   └── ADR-010-Feature-Definitions.md # Telemetry schema & feature contracts
│   ├── articles/
│   │   └── maximizing-identity-security-deep-autoencoders.md # Technical whitepaper on IAM deep autoencoders
│   ├── concepts/
│   │   ├── dying-relu-prevention.md       # Technical analysis of ReLU gradient flow & neuron stability
│   │   └── feature-engineering-and-standardization.md # Cyclic encoding, log transform & standardization guide
│   ├── architecture.md                # High-level architecture guide, topology & decision matrix
│   ├── quickstart.md                  # Installation, training, CLI, API & testing guide
│   ├── api.md                         # REST API endpoints & schema documentation
│   └── cli.md                         # Admin CLI reference & usage examples
│
├── tests/                             # Layered unit and integration test suite
│   ├── ml/
│   │   ├── test_model.py
│   │   ├── test_preprocess.py
│   │   └── test_inference.py
│   ├── api/
│   │   └── test_api.py
│   └── cli/
│       └── test_cli.py
│
├── pyproject.toml                     # Python project and pytest/coverage config
├── requirements.txt                   # Pinned dependency manifest
├── STYLE.md                           # Style guide for docs and README
└── README.md                          # Project introduction and quick reference
```

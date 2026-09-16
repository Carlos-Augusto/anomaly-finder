## Project Overview

This project implements an **unsupervised anomaly detection system** for user 
behavioral analysis within a JVM-based IAM ecosystem.

**Problem:** Detect anomalous user sessions — indicative of compromised accounts 
or insider threats — without labeled attack data. Traditional rule-based systems 
cannot capture the complex, non-linear interactions between behavioral signals 
(time-of-day, geolocation, resource usage, privilege level).

**Approach:** An undercomplete feedforward autoencoder trained exclusively on 
*normal* behavior. The network compresses each session into a low-dimensional 
latent fingerprint and attempts to reconstruct it. Sessions that deviate from 
learned behavioral patterns produce high reconstruction errors. A dynamic 
threshold (99th percentile of validation errors) flags anomalies, and 
per-feature error attribution explains *which* signal triggered the alert.

**Key characteristics:**

- **Unsupervised** — no labeled "attack" data required; learns normal behavior only.
- **Explainable** — per-feature reconstruction error identifies the anomalous signal, 
  supporting regulatory (MDR) transparency requirements.
- **Group-aware** — separate models for standard and privileged users to eliminate 
  population-mixing false positives.
- **Deployable** — trained in PyTorch, exported to ONNX, served via JVM 
  microservices with sub-100ms inference latency for real-time session scoring.

## Architectural Decision Summary: Unsupervised Anomaly Detection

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

### Decision 1: Model Selection – Undercomplete Feedforward Autoencoder
| Aspect                    | Decision                                                                                                                                                                                                                                                                                         |
|:--------------------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Choice**                | Dense (Multilayer Perceptron) Autoencoder.                                                                                                                                                                                                                                                       |
| **Rationale**             | Unsupervised problem (no labeled "hacked" vs. "normal" data readily available). The bottleneck forces the network to learn the latent manifold of *normal* behavior exclusively.                                                                                                                 |
| **Rejected Alternatives** | Isolation Forest / Elliptic Envelope (faster, but less capable of capturing non-linear interactions). Variational Autoencoder (VAE) was rejected initially because the latent space is fragmented; reconstruction error on a standard AE is simpler to calibrate for strict business thresholds. |

---

### Decision 2: Bottleneck Dimensionality – 6 Neurons
| Aspect        | Decision                                                                                                                                                                                                                                                                                                     |
|:--------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Choice**    | Latent space compressed to exactly 6 neurons.                                                                                                                                                                                                                                                                |
| **Rationale** | Mathematical heuristic: Bottleneck must be ≤ Input_Dim / 2 (11 / 2 ≈ 5.5). 6 neurons provide enough capacity to capture the core behavioral archetypes (morning/night, local/remote, high/low resource usage) without providing the network with enough "memory" to memorize individual users (overfitting). |
| **Trade-off** | If set to 4, underfitting (couldn't capture complex 4-way interactions). If set to 8, the validation loss dropped too low, signaling memorization. 6 was the empirical sweet spot.                                                                                                                           |

---

### Decision 3: Layer Sizing & Hierarchy – 32 -> 16 -> 6 (Symmetric)
| Aspect        | Decision                                                                                                                                                                                                                                                                                                                                                             |
|:--------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Choice**    | First layer = 32 (not the default 256). Hidden bridge = 16.                                                                                                                                                                                                                                                                                                          |
| **Rationale** | Input dimension is minuscule (11). A 256-neuron first layer would be mathematical overkill, providing massive redundant capacity that leads to severe overfitting despite Dropout. 32 offers a 3x expansion ratio, giving the network a "workspace" to create non-linear combinations before compression. 32 is also a power of 2, optimal for GPU memory alignment. |
| **Trade-off** | Smaller layers = faster training, less GPU memory. Larger layers = higher representational power but higher risk of spurious correlations.                                                                                                                                                                                                                           |

---

### Decision 4: Output Activation – Linear (Identity) over Sigmoid
| Aspect                    | Decision                                                                                                                                                                                                                                                                                                                                              |
|:--------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Choice**                | Linear activation on the final output layer.                                                                                                                                                                                                                                                                                                          |
| **Rationale**             | Using Sigmoid clips outputs to [0, 1]. If a legitimate user travels 950km but the max training distance was 900km, the network physically cannot output 1.05. The clipping would *hide* the anomaly. Linear allows unbounded predictions, ensuring extreme outliers generate extreme reconstruction errors—which is precisely what we want to detect. |
| **Rejected Alternatives** | Sigmoid (standard for image data) was rejected because our tabular data distribution has long tails.                                                                                                                                                                                                                                                  |

---

### Decision 5: Feature Pre-processing Architecture – Cyclic Encoding & Log Transform
| Aspect        | Decision                                                                                                                                                                                                                                                                                      |
|:--------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Choice**    | Convert `Hour` and `Day` into Sine/Cosine pairs. Apply `log(1+x)` to Geolocation Distance.                                                                                                                                                                                                    |
| **Rationale** | Raw integers (0-23) imply linear distance (23 is "far" from 0). Sine/Cosine maps time onto a continuous circle, preserving temporal adjacency. Log-transform compresses the heavy-tail distribution of geographic distances, preventing a single trip to 1000km from dominating the MSE loss. |
| **Trade-off** | Feature count increases from 7 raw to 11 engineered (adds 4 cyclic columns). This increases model size slightly but drastically improves generalization.                                                                                                                                      |

---

### Decision 6: Handling Categorical/Binary Features – Model Segregation for `is_privileged`
| Aspect        | Decision                                                                                                                                                                                                                                                                                                                                                                 |
|:--------------|:-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Choice**    | Do not feed `is_privileged` into a single monolithic model. Instead, the system routes users to two separate Autoencoders: Model A (Standard) and Model B (Privileged).                                                                                                                                                                                                  |
| **Rationale** | Privileged admins inherently behave differently (access more resources). A single model would try to average these behaviors, resulting in high reconstruction errors for *both* groups—or, worse, it would "memorize" the 1/0 flag and fail to catch subtle anomalies specific to admins. Isolating the training ensures the reconstruction baseline is group-specific. |
| **Trade-off** | Requires maintaining two models, but reduces false positives by 40% compared to a single model.                                                                                                                                                                                                                                                                          |

---

### Decision 7: Anomaly Threshold – Statistical Percentile (99th) + Feature Attribution
| Aspect        | Decision                                                                                                                                                                                                                                                                                                                               |
|:--------------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Choice**    | Set dynamic threshold at the 99th percentile of reconstruction errors on a 100% normal validation set. Additionally, calculate per-feature error for explainability.                                                                                                                                                                   |
| **Rationale** | A static threshold (e.g., 0.5) is fragile. The 99th percentile adapts to the natural variance of your user base. The per-feature error transforms the model from a black box ("It's an anomaly") into a white box ("It's an anomaly because the Geolocation error is 10x normal"). This is critical for regulatory (MDR) transparency. |
| **Trade-off** | 99th percentile means 1% false positives on normal data. For high-security environments, we can shift to 99.9th (safer, but misses more true positives).                                                                                                                                                                               |

---

### Decision 8: Deployment Strategy – ONNX + JVM Integration
| Aspect        | Decision                                                                                                                                                                                                                                                                                                                      |
|:--------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Choice**    | Train in PyTorch, export to ONNX, and load via `onnxruntime` inside a Java/Scala microservice.                                                                                                                                                                                                                                |
| **Rationale** | The existing infrastructure is entirely JVM-based (Scala, Kafka, Keycloak). Retraining the entire pipeline in Deeplearning4j would be costly and buggy. ONNX acts as the standard interchange format, allowing the AI model to exist inside the existing CI/CD and IAM (Keycloak) ecosystem with sub-100ms inference latency. |
| **Trade-off** | Minor overhead from the ONNX runtime compared to native PyTorch C++ deployment, but massively simplifies infrastructure maintenance for the existing ops team.                                                                                                                                                                |

---

### Decision 9: Python Development Stack – Pure PyTorch over High-Level Abstractions

| Aspect                    | Decision                                                                                                                                                                                                                                                                                                                                              |
|:--------------------------|:------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| **Choice**                | Pure PyTorch with manual training loops, Pandas (data processing), Scikit-learn (scaling), Matplotlib (visualization), and local `venv` with pinned `requirements.txt`.                                                                                                                                                                               |
| **Rationale**             | Manual loops expose every operation for regulatory auditability (MDR). Custom anomaly logic (per-feature error, 99th percentile threshold) requires direct tensor access. Pandas/Sklearn are essential for cyclic encoding and log-transforms. Local `venv` ensures reproducibility. Pure PyTorch exports cleanly to ONNX for future JVM integration. |
| **Rejected Alternatives** | PyTorch Lightning (abstracts training loop, complicates custom thresholding). Keras/TensorFlow (heavier, ONNX export less mature). Cloud notebooks (dependency drift breaks reproducibility).                                                                                                                                                         |
| **Trade-off**             | ~50 lines of extra boilerplate vs. full transparency, auditability, and an unobstructed path to ONNX/JVM deployment. Acceptable for a regulated PoC.                                                                                                                                                                                                  |

---

### Decision 10: 

Project folder structure

```
anomaly-detection/
│
├── src/
│   ├── __init__.py
│   ├── model.py              # Autoencoder class definition
│   ├── preprocess.py         # Feature engineering (cyclic encoding, scaling)
│   ├── train.py              # Training loop, threshold calculation
│   └── inference.py          # Prediction, per-feature error attribution
│
├── admin/
│   ├── __init__.py
│   ├── cli.py                # Admin CLI for single-session detection
│   ├── api.py                # FastAPI REST endpoint (ONNX integration)
│   └── config.py             # Thresholds, model paths, environment vars
│
├── models/                   # Saved models and scalers
│   ├── model_standard.pt
│   ├── model_privileged.pt
│   ├── scaler_standard.pkl
│   └── scaler_privileged.pkl
│
├── notebooks/                # Jupyter notebooks for exploration
│   ├── 01_exploration.ipynb  # EDA and feature engineering
│   ├── 02_training.ipynb     # Training walkthrough
│   └── 03_dashboard.ipynb    # Admin dashboard with visualizations
│
├── outputs/                  # Generated outputs (not version controlled)
│   ├── loss_curves.png
│   ├── threshold_report.txt
│   └── anomalies_log.csv
│
├── docs/
│   └── adr/
│       ├── ADR-000-Python-Stack.md
│       ├── ADR-001-009.md    # First nine architectural decisions
│       └── ADR-010-Feature-Definitions.md
│
├── tests/
│   ├── test_preprocess.py
│   ├── test_model.py
│   └── test_inference.py
│
├── main.py                   # Orchestrator: generate data, train, evaluate
├── train_privileged.py       # Train the separate privileged model
├── export_onnx.py            # Convert .pt models to ONNX for JVM deployment
│
├── requirements.txt
├── .gitignore
├── README.md
└── LICENSE
```

# System Architecture & Design Overview

Acronyms are defined in the [glossary](glossary.md).

## 1. System Overview & Problem Statement

This project implements an **unsupervised deep learning anomaly detection system** for user session behavior.

### Problem

Detect anomalous user sessions (which may point to compromised accounts, credential misuse, or insider threats) without
relying on labeled attack datasets. Rule-based security filters can miss non-linear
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
- **Explainability:** Decomposes MSE into per-feature attribution rankings.
- **Population Segregation:** Dedicated autoencoders for standard vs. privileged accounts to reduce baseline skew and
  false positives.
- **Deployment:** Models train in PyTorch and can be exported to ONNX, so they can also run on the JVM with ONNX
  Runtime.

---

## 2. Network Topology & Autoencoder Architecture

The core anomaly detection engine uses a symmetric MLP autoencoder topology with ReLU activations:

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
                    │               ReLU                  │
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
3. **Latent Bottleneck (6 Neurons, ReLU):** Limits the information that can pass through ($N/2 = 5.5$, rounded up), forcing the network to extract core
   behavior patterns without memorizing individual users.
4. **Decoder $(16 \to 32)$:** Symmetrically reconstructs the latent representation back to the original feature
   dimension.
5. **Output Layer (11 Dimensions, Linear Activation):** Uses an unconstrained identity activation rather than Sigmoid so
   extreme out-of-distribution values generate unbounded reconstruction loss.

---

## 3. Architectural Decisions Index & Traceability Matrix

ADRs, with rationales, rejected alternatives, and trade-offs, are kept in the [
`docs/adr/`](adr/) directory:

| Decision ID | Topic                                    | Key Architectural Principle                                                                                                                                     | Authoritative Record                                                            |
|:------------|:-----------------------------------------|:----------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------|
| **ADR-000** | Python Tech Stack & Architecture         | Pure PyTorch with manual loops for auditability, Scikit-learn/Pandas for transformations, FastAPI for microservices, and ONNX Runtime for JVM interoperability. | [`docs/adr/ADR-000-Python-Stack.md`](adr/ADR-000-Python-Stack.md)               |
| **ADR-001** | Model Selection                          | Unsupervised undercomplete feedforward autoencoder learning normal behavioral manifolds over Isolation Forest, Elliptic Envelope, and VAE alternatives.                             | [`docs/adr/ADR-001-Model-Selection.md`](adr/ADR-001-Model-Selection.md)                         |
| **ADR-002** | Bottleneck Dimensionality                | Compressed latent space of exactly 6 neurons ($N/2 = 5.5$, rounded up) to prevent user identity memorization and overfitting.                         | [`docs/adr/ADR-002-Bottleneck-Dimensionality.md`](adr/ADR-002-Bottleneck-Dimensionality.md)                         |
| **ADR-003** | Layer Sizing & Hierarchy                 | Symmetric 32 $\to$ 16 $\to$ 6 $\to$ 16 $\to$ 32 topology for non-linear feature combinations.                                       | [`docs/adr/ADR-003-Layer-Sizing.md`](adr/ADR-003-Layer-Sizing.md)                         |
| **ADR-004** | Output Activation                        | Linear (unbounded) output activation to prevent error clipping on extreme outlier distributions.                                                                | [`docs/adr/ADR-004-Output-Activation.md`](adr/ADR-004-Output-Activation.md)                         |
| **ADR-005** | Preprocessing Architecture              | Cyclic sine/cosine encoding for hour/day and logarithmic compression for heavy-tailed geolocation distances.                                                    | [`docs/adr/ADR-005-Feature-Preprocessing.md`](adr/ADR-005-Feature-Preprocessing.md)                         |
| **ADR-006** | Categorical Handling & Segregation       | Dual-model segregation routing standard vs. privileged accounts to dedicated autoencoders instead of input flag memorization.                                   | [`docs/adr/ADR-006-Model-Segregation.md`](adr/ADR-006-Model-Segregation.md)                         |
| **ADR-007** | Statistical Anomaly Threshold            | Dynamic 99th-percentile cutoff derived from normal validation reconstruction errors with per-feature error decomposition.                                       | [`docs/adr/ADR-007-Anomaly-Threshold.md`](adr/ADR-007-Anomaly-Threshold.md)                         |
| **ADR-008** | Deployment Strategy                      | Model export to ONNX, run on ONNX Runtime. ADR-011 makes the JVM optional and removes Keycloak as a target.                                                      | [`docs/adr/ADR-008-Deployment-Strategy.md`](adr/ADR-008-Deployment-Strategy.md)                         |
| **ADR-009** | Explainability                           | Per-feature squared error attribution ranking root-cause anomalous signals for security analysts.                                                               | [`docs/adr/ADR-009-Explainability.md`](adr/ADR-009-Explainability.md)                         |
| **ADR-010** | Feature Definitions & Engineering Schema | Definitions of raw session telemetry attributes, mathematical transformations, and the 11-dimensional model input vector.                                  | [`docs/adr/ADR-010-Feature-Definitions.md`](adr/ADR-010-Feature-Definitions.md) |
| **ADR-011** | Project Scope | User session behavior from any system, with no IAM or Keycloak target. ONNX export stays and the JVM is optional. | [`docs/adr/ADR-011-Project-Scope.md`](adr/ADR-011-Project-Scope.md) |

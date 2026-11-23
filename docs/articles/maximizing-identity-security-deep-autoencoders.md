# Behavioral Anomaly Detection with Deep Autoencoders

Securing modern enterprise infrastructure requires balancing two critical operational outcomes: preventing catastrophic
data breaches and minimizing investigative waste caused by false-positive alert fatigue. Traditional rule-based security
perimeters often fail this balance. Static rules struggle with multi-dimensional behavioral interactions (such as subtle
shifts in access timing, unusual geographic movement, and privilege abuse), either generating unmanageable noise or
missing sophisticated attacks entirely.

The `anomaly-finder` project addresses this challenge by deploying an unsupervised deep learning framework tailored for
Identity and Access Management (IAM) environments (including Keycloak and enterprise systems based on the Java Virtual Machine (JVM)). By modeling
baseline normal behavior and measuring deviations via reconstruction loss, the Mean Squared Error (MSE), the system delivers high-utility anomaly
detection, sub-100ms operational latency, and actionable root-cause explainability.

---

## The Operational Challenge in IAM Security

Enterprise systems generate millions of authentication events daily. In this high-throughput environment, human security
analysts represent a finite, high-value resource. Every minute spent investigating a false alarm is a minute diverted
from active incident mitigation.

Static thresholds (such as fixed rate-limits or simple geo-velocity rules) suffer from distinct failure modes:

- **High False Positive Rates:** Normal fluctuations (such as an administrator handling an off-hours outage or remote
  staff traveling) frequently trigger rigid rules.
- **Blindness to Complex Correlations:** Attackers utilizing valid credentials often evade single-feature triggers by
  remaining just beneath discrete thresholds, even when the aggregate combination of access time, data volume, and
  resource variety is statistically improbable.
- **Supervised Data Scarcity:** Real-world breach datasets are scarce, highly imbalanced, and continually shifting.
  Training supervised classifiers on known attack signatures leaves infrastructure vulnerable to novel zero-day
  techniques.

---

## System Architecture with Unsupervised Manifold Learning

To maximize detection efficacy without requiring labeled attack data, the system employs a symmetric, undercomplete
feedforward autoencoder. The network learns a low-dimensional manifold capturing standard user behavior, ensuring that
anomalous sessions generate measurably elevated reconstruction error.

```
Raw Telemetry (Keycloak / IAM Logs)
               │
               ▼
┌──────────────────────────────────────────────┐
│  Feature Engineering & Preprocessing         │
│  - Cyclic Sine/Cosine Encoding (Hour/Day)    │
│  - Logarithmic Compression: log1p(GeoDist)   │
│  - Continuous Scaling (StandardScaler)       │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
┌──────────────────────────────────────────────┐
│       Population Router (is_privileged)      │
└──────────────┬────────────────┬──────────────┘
               │                │
      (is_privileged = 0)      (is_privileged = 1)
               ▼                ▼
     ┌──────────────────┐   ┌──────────────────┐
     │ Standard Model   │   │ Privileged Model │
     │ (Autoencoder)    │   │ (Autoencoder)    │
     └─────────┬────────┘   └─────────┬────────┘
               │                      │
               └──────────┬───────────┘
                          │
                          ▼
┌──────────────────────────────────────────────┐
│  Statistical Thresholding & Explainability   │
│  - MSE vs. 99th-Percentile Calibration       │
│  - Per-Feature Attribution: (x_i - x̂_i)²     │
└──────────────────────┬───────────────────────┘
                       │
                       ▼
            Sub-100ms Inference API /
            Keycloak Event Interceptor
```

### Layer Topology and Latent Compression

The autoencoder architecture enforces information compression to prevent identity memorization while preserving
generalized behavioral archetypes:

1. **Input Layer (11 Features):** Receives the standardized feature vector.
2. **Encoder Stage (`11 -> 32 -> 16`):** Expands inputs into higher-dimensional combinations with Rectified Linear Unit (ReLU) activations,
   Batch Normalization, and 15% Dropout to capture non-linear interactions across features, followed by progressive
   compression.
3. **Latent Bottleneck (`6 Neurons`):** Constrains the latent space to fewer than half the input dimensions ($\le N/2$).
   This bottleneck compels the network to capture essential systemic dynamics rather than memorizing individual
   sessions.
4. **Decoder Stage (`16 -> 32 -> 11`):** Symmetrically reconstructs the original feature representation from the latent
   space.
5. **Linear Output Layer:** Unlike bounded activations (e.g., Sigmoid), an unconstrained linear output prevents error
   clipping on severe out-of-distribution values, allowing extreme anomalies to produce appropriately massive
   reconstruction penalties.

---

## Deterministic Feature Engineering Schema

Neural networks perform best when input geometry reflects underlying domain realities. The preprocessing pipeline
transforms heterogeneous telemetry into an 11-dimensional engineered vector:

- **Cyclic Time Representation:** Time features (`hour` $\in [0, 24)$ and `day_of_week` $\in [0, 6]$) wrap around
  continuously. Treating 23:00 and 00:00 as distant numbers distorts distance metrics. The pipeline applies
  trigonometric sine/cosine transformations:
  ```
  sin_hour = sin(2 * π * hour / 24)
  cos_hour = cos(2 * π * hour / 24)
  sin_day  = sin(2 * π * day_of_week / 7)
  cos_day  = cos(2 * π * day_of_week / 7)
  ```
- **Logarithmic Compression of Heavy Tails:** Geolocation distance (`geo_distance`) spans multiple orders of magnitude
  (from local access to thousands of kilometers). Applying `log1p(geo_distance) = log(1 + geo_distance)` dampens extreme
  numerical variance while preserving relative geographic divergence.
- **Continuous Session Telemetry:** Measures such as `session_duration`, `resource_access_count`, `failed_login_count`,
  `data_transfer_mb`, `concurrent_sessions`, and `action_count` are scaled via `StandardScaler` to zero mean and unit
  variance ($z = (x - \mu) / \sigma$).

---

## Mitigating Bias with Dual-Model Population Segregation

A common pitfall in enterprise anomaly detection is combining disparate user cohorts into a single model. Administrative
and service accounts naturally exhibit higher data transfer volumes, greater session concurrency, and wider resource
access spans than standard business users.

To prevent skewing the baseline:

- Sessions are segmented by `is_privileged`.
- **Standard Users** are evaluated against `model_standard.pt` and `scaler_standard.pkl`.
- **Privileged Users** are evaluated against `model_privileged.pt` and `scaler_privileged.pkl`.

This routing strategy eliminates false positives caused by normal administrative activity while maintaining sensitive
anomaly baselines for regular accounts.

---

## Statistical Thresholding and Root-Cause Explainability

Detection utility depends on precision and interpretability. The system calibrates decision boundaries dynamically at
the 99th percentile of reconstruction errors on validation data (`thresholds.json`), systematically bounding expected
false alarm rates to 1% under nominal conditions.

When an aggregate reconstruction error exceeds the threshold:

$$\text{MSE} = \frac{1}{D} \sum_{i=1}^{D} (x_i - \hat{x}_i)^2 > \tau$$

The system calculates per-feature attribution:

$$\text{Attribution}_i = (x_i - \hat{x}_i)^2$$

By identifying the dimension with the highest contribution, the engine immediately outputs the primary trigger (e.g.,
`failed_login_count` indicating credential stuffing, or `log_geo_distance` indicating impossible travel). This
attribution empowers security operations teams to triage incidents in seconds without reverse-engineering model weights.

---

## Production Deployment & Interoperability

To deliver maximum practical utility, the system is designed for low friction across the enterprise software stack:

- **PyTorch Training & Verification:** Fully auditable, scriptable training loops with neuron stability safeguards and
  gradient tracking (`src/anomaly_finder/ml/train.py`, `scripts/train_privileged.py`).
- **ONNX Runtime Export:** Models export to Open Neural Network Exchange (ONNX) `.onnx` graphs (`scripts/export_onnx.py`), enabling JVM microservices and
  Keycloak event listeners to execute inference in sub-100ms windows without requiring dedicated GPU infrastructure.
- **FastAPI REST Service & Admin CLI:** Provides endpoints (`/score`, `/health`, `/thresholds`) and terminal
  inspection utilities (`src/anomaly_finder/cli/cli.py`) for live scoring, automated validation, and continuous auditing.

---

## Summary of System Utility

The `anomaly-finder` framework delivers a balanced, high-efficiency security architecture:

1. **Reduces Security Risk:** Detects complex, multi-variable account takeovers and zero-day behavioral anomalies
   without requiring prior attack labels.
2. **Minimizes Analyst Overhead:** Dynamic 99th-percentile calibration and per-feature attribution eliminate alert
   fatigue and accelerate incident resolution.
3. **Optimizes Computational Resources:** Lightweight symmetric Multilayer Perceptron (MLP) autoencoders combined with ONNX JVM deployment
   deliver sub-100ms real-time evaluation with minimal hardware overhead.

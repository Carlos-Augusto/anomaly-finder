# ADR-010: Behavioral Feature Definitions & Engineering Schema

Acronyms are defined in the [glossary](../glossary.md).

## Status

Accepted. [ADR-011](ADR-011-Project-Scope.md) supersedes only the IAM scope. The feature definitions and transformations
stay in effect.

## Context & Problem Statement

User behavioral anomaly detection in IAM requires monitoring sessions across temporal,
spatial, authentication, and workload dimensions. Raw session telemetry combined from several sources, such as
login events, application logs, and network logs, contains mixed data types: cyclic temporal metrics, unbounded heavy-tailed geographic
distances, discrete event counts, continuous resource volumes, and account privilege classifications.

To ensure deterministic model training, consistent REST API/CLI data contracts, and explainable root-cause attribution,
a formal definition of all raw telemetry features,
engineering transformations, and the 11-dimensional model input vector is required.

---

## Decision

The feature schema has two tiers: **Tier 1 (Raw Telemetry Features + Routing Flag)** and **Tier
2 (Engineered Input Vector)**.

### 1. Raw Session Telemetry (`RAW_FEATURE_NAMES` + Routing Flag)

| Index | Feature Name            | Data Type       | Units / Range        | Description & Behavioral Significance                                                                                                                                                 |
|:------|:------------------------|:----------------|:---------------------|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| 0     | `hour`                  | `int` / `float` | `0 <= hour < 24`             | Hour of day when the session was initiated (UTC or local normalized). Captures off-hours access patterns.                                                                             |
| 1     | `day_of_week`           | `int` / `float` | `0-6`              | Day of week (`0` = Monday, `6` = Sunday). Identifies weekend vs. weekday anomalous access.                                                                                            |
| 2     | `geo_distance`          | `float`         | Kilometers $(\ge 0)$ | Distance along the Earth's surface from the user's historical baseline location. Identifies impossible travel and geographically anomalous access.                                                     |
| 3     | `session_duration`      | `float`         | Seconds $(\ge 0)$    | Total active duration of the user session. Flags unusually short automated scripts or abnormally prolonged persistent connections.                                                    |
| 4     | `resource_access_count` | `int` / `float` | Count $(\ge 0)$      | Number of distinct services, endpoints, or assets accessed. Detects reconnaissance and broad lateral movement.                                                                        |
| 5     | `failed_login_count`    | `int`           | Count $(\ge 0)$      | Number of failed authentication attempts preceding session establishment. Flags brute-force and credential-stuffing attacks.                                                          |
| 6     | `data_transfer_mb`      | `float`         | Megabytes $(\ge 0)$  | Total outbound and inbound data volume transferred during the session. Detects data staging and exfiltration attempts.                                                                  |
| 7     | `concurrent_sessions`   | `int`           | Count $(\ge 1)$      | Number of simultaneous active sessions under the user account. Detects shared credentials and unauthorized concurrent usage.                                                          |
| 8     | `action_count`          | `int`           | Count $(\ge 0)$      | Total discrete API calls, clicks, or interactions executed during the session. Measures session intensity and automation.                                                             |
| 9     | `is_privileged`         | `int` / `bool`  | `0` or `1`           | Binary routing flag. Indicates administrative/privileged accounts. **Note:** As per ADR-006, this is not fed to the model; it routes sessions between Standard and Privileged models. |

---

### 2. Feature Engineering & Transformations

Raw features are transformed deterministically via `src/anomaly_finder/ml/preprocess.py:engineer_features`:

> **Note:** Identifiers inside LaTeX `\text{}` blocks use camelCase (e.g., `\text{sinHour}`, `\text{dayOfWeek}`) because
> GitHub renders underscores (`_`) within `\text{}` incorrectly or complains about them.

1. **Cyclic Temporal Encoding (Trigonometric Sine/Cosine Pairs):**
    - **Hour:** Period $T = 24$.

$$
\text{sinHour} = \sin\left (\frac{2\pi \cdot \text{hour}}{24}\right), \quad \text{cosHour} = \cos\left (\frac{2\pi \cdot \text{hour}}{24}\right)
$$

- **Day of Week:** Period $T = 7$.

$$
\text{sinDay} = \sin\left (\frac{2\pi \cdot \text{dayOfWeek}}{7}\right), \quad \text{cosDay} = \cos\left (\frac{2\pi \cdot \text{dayOfWeek}}{7}\right)
$$

- *Rationale:* Preserves circular adjacency ($23\text{h}$ is adjacent to $0\text{h}$; Sunday is adjacent to Monday)
  without introducing false linear boundaries.

2. **Heavy-Tail Compression:**
    - **Log-Distance:**

$$
\text{logGeoDistance} = \ln (1 + \max (0, \text{geoDistance}))
$$

- *Rationale:* Compresses skewed multi-thousand-kilometer distributions, preventing extreme distances from overpowering
  Mean Squared Error loss gradients.

3. **Continuous Standardization (`StandardScaler`):**
    - Applied to all 11 engineered features:

$$
z = \frac{x - \mu}{\sigma}
$$

- *Rationale:* Normalizes feature distributions to zero mean and unit variance, so that training treats scales evenly
  across all input dimensions.

---

### 3. Model Input Vector Specification (`ENGINEERED_FEATURE_NAMES`)

The autoencoder expects an exact 11-dimensional float vector:

1. `sin_hour` (Index 0)
2. `cos_hour` (Index 1)
3. `sin_day` (Index 2)
4. `cos_day` (Index 3)
5. `log_geo_distance` (Index 4)
6. `session_duration` (Index 5)
7. `resource_access_count` (Index 6)
8. `failed_login_count` (Index 7)
9. `data_transfer_mb` (Index 8)
10. `concurrent_sessions` (Index 9)
11. `action_count` (Index 10)

---

### 4. Explainability and Per-Feature Attribution Mapping

In accordance with ADR-007 and ADR-009, when a session is flagged as anomalous, the inference engine calculates the
squared reconstruction error across each of the 11 engineered dimensions:

$$
\text{attribution}_i = (x_i - \hat{x}_i)^2
$$

The feature with the highest reconstruction error is reported as `top_signal` to explain the root cause (e.g.,
`failed_login_count` or `log_geo_distance`).

---

## Consequences

### Positive

- **Deterministic Data Contracts:** Defines the schemas across CLI (`src/anomaly_finder/cli/cli.py`), REST API
  (`src/anomaly_finder/api/api.py`), preprocessing (`src/anomaly_finder/ml/preprocess.py`), and inference engine (`src/anomaly_finder/ml/inference.py`).
- **Traceability:** Documents all analyzed behavioral
  indicators and their mathematical transformations.
- **Model Stability:** Reduces the risk of gradient explosion from unscaled inputs or cyclic boundary artifacts.

### Negative / Trade-offs

- **Schema Coupling:** Adding or removing raw signals requires updating `RAW_FEATURE_NAMES`, `ENGINEERED_FEATURE_NAMES`,
  retraining both models (`model_standard.pt`, `model_privileged.pt`), refitting scalers (`scaler_standard.pkl`,
  `scaler_privileged.pkl`), and re-exporting ONNX models.

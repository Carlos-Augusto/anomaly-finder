# Feature Engineering, Cyclic Encoding & Standardization Guide

This document provides a mathematical and operational explanation of the feature engineering and
preprocessing transformations used in the Identity and Access Management (IAM) Behavioral Anomaly Detection pipeline (`src/anomaly_finder/ml/preprocess.py`, Architectural Decision Record (ADR) ADR-010).

---

## 1. Cyclic Temporal Encoding (`Hour` and `Day of Week`)

### 1.1 The Problem with Linear Numerical Representations

Using raw linear integers (e.g., `0-23` for hour of day or `0-6` for day of week) introduces artificial structural
discontinuities into mathematical models:

- **Hour of Day $(T = 24)$:** `23:00` (11 PM) and `00:00` (midnight) are adjacent in reality (separated by 1 hour), but
  linearly separated by $|23 - 0| = 23$, the maximum possible distance in the feature space.
- **Day of Week $(T = 7)$:** Sunday (`6`) and Monday (`0`) are contiguous in time, yet linear distance
  calculates $|6 - 0| = 6$.
- **Day of Month / Day of Year:** Similar boundary cliffs occur across month transitions (`31` $\to$ `1`, jump of 30) or
  year transitions (`365` $\to$ `1`, jump of 364).

```
Linear representation:
0 (00:00) ------------------- 12 (12:00) ------------------- 23 (23:00)
|                                                                     |
+===================== Artificial Boundary Cliff =====================+
```

### 1.2 Negative Consequences of Linear Temporal Scales

1. **Suboptimal Anomaly Detection (False Positives & Alert Fatigue):**
    - User sessions spanning midnight (e.g., active from `23:45` to `00:15`) or weekend transitions appear as extreme,
      discontinuous shifts across the feature distribution.
    - For reconstruction models (like autoencoders) and distance metrics, this artificial jump generates inflated
      reconstruction loss on perfectly normal behavior.
2. **Security Vulnerabilities (False Negatives):**
    - A network forced to accommodate unnatural step discontinuities at boundaries struggles to learn smooth baselines
      for off-hours activity, creating blind spots where genuine off-hours anomalies are missed.
3. **Distorted Gradient Optimization:**
    - Neural network weights update via continuous loss gradients. Sharp boundary artifacts introduce steep, erratic
      gradients, slowing convergence and forcing model capacity to be wasted on memorizing edge transitions.

### 1.3 Trigonometric Cyclic Transformation (Unit Circle Mapping)

To preserve continuous geometric adjacency, cyclic features are projected onto a 2D Cartesian unit circle using sine
and cosine pairs:

> **Note:** Identifiers inside LaTeX `\text{}` blocks use camelCase (e.g., `\text{sinHour}`, `\text{dayOfWeek}`) because
> GitHub renders underscores (`_`) within `\text{}` incorrectly or complains about them.

#### Hour of Day $(T = 24)$

$$
\text{sinHour} = \sin\left (\frac{2\pi \cdot \text{hour}}{24}\right), \quad \text{cosHour} = \cos\left (\frac{2\pi \cdot \text{hour}}{24}\right)
$$

#### Day of Week $(T = 7)$

$$
\text{sinDay} = \sin\left (\frac{2\pi \cdot \text{dayOfWeek}}{7}\right), \quad \text{cosDay} = \cos\left (\frac{2\pi \cdot \text{dayOfWeek}}{7}\right)
$$

#### Key Advantages

- **Euclidean Equidistance:** The distance between `23:00` and `00:00` is identical to the distance between `12:00` and
  `13:00`:

$$
\Delta = \sqrt{ (\sin\theta_1 - \sin\theta_2)^2 + (\cos\theta_1 - \cos\theta_2)^2} = 2\sin\left (\frac{|\theta_1 - \theta_2|}{2}\right)
$$

- **Smooth Gradient Surface:** Bounded within $[-1.0, 1.0]$, eliminating boundary friction and enabling stable, rapid
  gradient descent.
- **Compact Dimensionality:** Preserves smooth circular geometry using only 2 continuous dimensions per cyclic signal
  (compared to 7 or 24 sparse dimensions with one-hot encoding).

---

## 2. Heavy-Tail Compression with Log-Transformation

### 2.1 The Problem with Raw Distance Metrics

Geolocation distances (`geo_distance`) exhibit heavy-tailed, exponential distributions ranging from $0\text{ km}$ (local
office access) to $15{,}000+\text{ km}$ (cross-continental travel).

Under squared error loss functions, uncompressed multi-thousand-kilometer values produce very large loss
values $(10{,}000^2 = 10^8)$, causing gradient spikes that destabilize training and drown out subtle
behavioral signals.

### 2.2 Mathematical Transformation (`log1p`)

$$
\text{logGeoDistance} = \ln (1 + \max (0, \text{geoDistance}))
$$

- Compresses wide dynamic ranges while remaining strictly non-negative.
- The $+1$ offset ensures that $0\text{ km}$ maps cleanly to $\ln (1) = 0$, preserving exact zero baseline distances
  without mathematical singularities $(\ln (0))$.

---

## 3. Continuous Standardization (`StandardScaler`)

### 3.1 Mathematical Definition (Z-Score Normalization)

Standardization rescales continuous variables using the empirical mean and standard deviation computed over the normal
baseline training dataset:

$$
z = \frac{x - \mu}{\sigma}
$$

Where:

- $x$: Raw input value for a given engineered feature.
- $\mu$: Empirical mean of the feature across training samples $(\mu = \frac{1}{N}\sum_{i=1}^N x_i)$.
- $\sigma$: Standard deviation of the feature across training
  samples $(\sigma = \sqrt{\frac{1}{N}\sum_{i=1}^N (x_i - \mu)^2})$.
- $z$: Standardized Z-score, expressing the input as the number of standard deviations from the population mean.

Post-transformation properties:

- **Centered Mean:** $\mu_z = 0$
- **Unit Variance:** $\sigma_z = 1$

---

### 3.2 Why Standardization is Applied Across All 11 Engineered Features

The 11 engineered features have very different units and scales:

| Feature Dimension       | Raw Engineered Scale | Physical Units           |
|:------------------------|:---------------------|:-------------------------|
| `sin_hour`, `cos_hour`  | `[-1.0, 1.0]`        | Unit circle coordinate   |
| `sin_day`, `cos_day`    | `[-1.0, 1.0]`        | Unit circle coordinate   |
| `log_geo_distance`      | `[0.0, ~9.6]`        | Log-kilometers           |
| `session_duration`      | `[0.0, ~50,000+]`    | Seconds                  |
| `resource_access_count` | `[0, ~100]`          | Discrete count           |
| `failed_login_count`    | `[0, ~10]`           | Discrete count           |
| `data_transfer_mb`      | `[0.0, ~10,000+]`    | Megabytes                |
| `concurrent_sessions`   | `[1, ~10]`           | Active sessions count    |
| `action_count`          | `[0, ~500]`          | Total interactions count |

Without standardization, high-magnitude features (`session_duration`, `data_transfer_mb`) would mathematically dominate
the objective function and neural activations, while critical security signals (such as `failed_login_count = 5`) would
exert negligible influence.

---

### 3.3 Rationale for Equal Optimization Dynamics

Standardization achieves four critical optimization and detection properties:

#### 1. Proportional Weight Gradients

In neural networks, the gradient of the loss with respect to weight $w_i$ in the initial linear layer is directly scaled
by input magnitude:

$$
\frac{\partial \mathcal{L}}{\partial w_i} \propto x_i \cdot \delta
$$

If $x_{\text{sessionDuration}} = 10{,}000$ and $x_{\text{failedLogin}} = 2$, weight updates for session duration
are $5{,}000\times$ larger. Standardization ensures that all input dimensions have commensurate gradient magnitude,
allowing the optimizer to learn features concurrently.

#### 2. Well-Conditioned Loss Surface & Rapid Convergence

Unscaled inputs create ill-conditioned, elongated elliptical ravines in parameter space. Gradient descent oscillates
across the steep walls rather than moving along the minimum. Standardizing features turns the loss landscape
into spherical/isotropic contours, enabling larger learning rates and faster, stable convergence.

#### 3. Balanced Reconstruction Error in Anomaly Scoring

The autoencoder anomaly score is based on Mean Squared Error (MSE) across the $D=11$ dimensions:

$$
\text{Loss} = \frac{1}{D}\sum_{i=1}^{D} (z_i - \hat{z}_i)^2
$$

By evaluating error in standardized $Z$-space, an anomaly of $+3\sigma$ in `failed_login_count` contributes the exact
same squared error $(3^2 = 9)$ as a $+3\sigma$ anomaly in `data_transfer_mb`. This ensures per-feature attribution
(`top_signal`) reflects statistical behavioral abnormality rather than raw metric size.

#### 4. Prevention of Activation Saturation & Dying Neurons

Centering all features around zero $(\mu = 0)$ keeps input signals within the active, non-saturated linear region of
activation functions, preventing extreme positive or negative pre-activations that trigger numerical instability or
dying Rectified Linear Unit (ReLU) states.

---

## 4. End-to-End Preprocessing Pipeline Summary

```
+---------------------------------------------------------------------------------------+
|                               Raw Session Telemetry                                   |
| [hour, day_of_week, geo_distance, session_duration, resource_access_count,            |
|  failed_login_count, data_transfer_mb, concurrent_sessions, action_count]             |
+---------------------------------------------------------------------------------------+
                                           |
                                           v
+---------------------------------------------------------------------------------------+
|                          Step 1: Feature Engineering                                  |
|  - hour [0,24)       --> sin_hour, cos_hour       (2D cyclic unit circle)             |
|  - day_of_week (0-6) --> sin_day, cos_day         (2D cyclic unit circle)             |
|  - geo_distance      --> log(1 + geo_distance)    (Heavy-tail log compression)        |
|  - 6 behavioral counts and metrics preserved directly                                 |
|  ==> 11 Intermediate Engineered Features                                              |
+---------------------------------------------------------------------------------------+
                                           |
                                           v
+---------------------------------------------------------------------------------------+
|                       Step 2: Continuous Standardization                              |
|  - z = (x - mu) / sigma applied across all 11 dimensions                              |
|  - Scalers fit strictly on normal baseline sessions                                   |
|  - Persisted as scaler_standard.pkl and scaler_privileged.pkl                         |
|  ==> 11-Dimensional Normalized Input Vector (Mean = 0, Std = 1)                       |
+---------------------------------------------------------------------------------------+
                                           |
                                           v
+---------------------------------------------------------------------------------------+
|                         Autoencoder Neural Network (11D)                              |
+---------------------------------------------------------------------------------------+
```

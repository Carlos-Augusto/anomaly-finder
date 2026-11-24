# Behavioral Anomaly Detection with Deep Autoencoders

Acronyms are also defined in the [glossary](../glossary.md).

An account with a valid password can still be in the wrong hands. A login at 3 AM, from a distant location, followed by a
large download may be an attack even when each signal alone looks acceptable. Fixed rules check signals one at a time, so
they can miss the combination or raise alerts on normal work.

The `anomaly-finder` project takes a different approach for Identity and Access Management (IAM) sessions. It learns what
normal sessions look like and flags the ones it cannot reproduce well. Each result also shows which signals
contributed most.

---

## Limits of Fixed Rules

Fixed rules, such as a rate limit or a maximum travel speed, have three common problems:

- **False positives:** An administrator handling an outage at night or an employee traveling for work can trigger a
  rule.
- **Missed combinations:** An attacker can stay below every individual limit while the combination of access time, data
  volume, and resources is unusual.
- **Few labeled attacks:** Training a classifier requires examples of attacks. These are rare, and a classifier trained
  on known attacks may miss new ones.

An autoencoder avoids the need for labeled attacks because it is trained only on normal sessions.

---

## System Overview

The system uses an undercomplete autoencoder, a neural network with a middle layer smaller than its input. It compresses
each session and then rebuilds it. Because it only sees normal sessions in training, unusual sessions tend to be
rebuilt with a larger error.

The model uses Mean Squared Error (MSE) to measure the difference between the input and the rebuilt session.

```
     Raw Session Telemetry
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
            REST API / Admin CLI
```

### Network Layers

The network is a symmetric Multilayer Perceptron (MLP), with these stages:

1. **Input (11 features):** Receives the standardized feature vector.
2. **Encoder (`11 -> 32 -> 16`):** Combines features using Rectified Linear Unit (ReLU) activations. The first layer also
   uses Batch Normalization and 15% Dropout.
3. **Bottleneck (6 neurons):** Uses half the input dimension ($N/2 = 5.5$), rounded up to 6. The small size limits
   memorization of individual sessions.
4. **Decoder (`16 -> 32 -> 11`):** Rebuilds the session from the bottleneck.
5. **Linear output:** Leaves values unbounded. A bounded activation such as Sigmoid would cap the output and hide part of
   the error for extreme sessions.

---

## Feature Engineering

The preprocessing step turns 9 raw signals into 11 features:

- **Cyclic time:** `hour` $\in [0, 24)$ and `day_of_week` $\in [0, 6]$ repeat, so 23:00 and 00:00 should be close
  together. Sine and cosine pairs preserve this:
  ```
  sin_hour = sin(2 * π * hour / 24)
  cos_hour = cos(2 * π * hour / 24)
  sin_day  = sin(2 * π * day_of_week / 7)
  cos_day  = cos(2 * π * day_of_week / 7)
  ```
- **Log distance:** `geo_distance` ranges from local access to thousands of kilometers.
  `log1p(geo_distance) = log(1 + geo_distance)` keeps large distances from dominating training.
- **Session measures:** `session_duration`, `resource_access_count`, `failed_login_count`, `data_transfer_mb`,
  `concurrent_sessions`, and `action_count` are used directly.

All 11 features are then scaled with `StandardScaler` to zero mean and unit variance, as measured on the training data
($z = (x - \mu) / \sigma$).

---

## Separate Models for Standard and Privileged Users

Privileged accounts often transfer more data and use more resources than standard accounts. One shared model would mix
the two patterns, so the `is_privileged` flag selects the model:

- **Standard users:** `model_standard.pt` and `scaler_standard.pkl`.
- **Privileged users:** `model_privileged.pt` and `scaler_privileged.pkl`.

This compares each session with its own group, which reduces false positives from routine administrative work.

---

## Threshold and Feature Attribution

The session score is the Mean Squared Error (MSE) between the input and the rebuilt session. A session is flagged when
its score exceeds a threshold $\tau$:

$$\text{MSE} = \frac{1}{D} \sum_{i=1}^{D} (x_i - \hat{x}_i)^2 > \tau$$

The threshold is the 99th percentile of errors on normal validation data, stored in `thresholds.json`. About 1% of normal
validation sessions therefore score above it. The rate in use can differ if real behavior differs from the validation
data.

For each session, the system also reports the error of every feature:

$$\text{Attribution}_i = (x_i - \hat{x}_i)^2$$

The feature with the largest error is returned as the top signal. A high `failed_login_count` may suggest credential
stuffing, and a high `log_geo_distance` may suggest impossible travel. The signal shows where to look first, but it does
not prove the cause.

---

## Deployment

- **Training:** PyTorch training loops are written out in `src/anomaly_finder/ml/train.py`, so each step can be inspected.
- **Export:** `scripts/export_onnx.py` exports the models to Open Neural Network Exchange (ONNX) format, for use in
  services on the Java Virtual Machine (JVM).
- **REST API:** FastAPI endpoints `/score`, `/score/batch`, `/health`, and `/thresholds`.
- **Admin CLI:** `src/anomaly_finder/cli/cli.py` scores one session and prints the error of each feature.

---

## Limitations

- The included training and evaluation data is synthetic. Results on real sessions have not been measured here.
- The models need retraining when normal behavior changes, because each threshold stays fixed until the next training run.
- Activity that closely resembles normal sessions can go unnoticed.

---

## Summary

The project trains on normal sessions, so it needs no attack labels. It compares each session with the matching user
group and reports which features contributed most to the score. The models can be exported to ONNX for use outside
Python.

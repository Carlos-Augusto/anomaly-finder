# Keycloak & IAM Behavioral Anomaly Detection Application Guide

This guide details how to integrate the `anomaly-finder` engine into an Identity & Access Management (IAM) ecosystem
centered on Keycloak, combined with reverse proxies and API gateways.

---

## 1. Integration Architecture Overview

In a production IAM deployment, behavioral telemetry originates from multiple layers across the infrastructure:

1. **Authentication Broker (Keycloak):** Emits user lifecycle events, authentication successes/failures, active user
   sessions, and client/realm role memberships.
2. **Reverse Proxy / API Gateway (e.g., Envoy, NGINX, Traefik, Kong):** Tracks request counts, network throughput
   (`data_transfer_mb`), endpoint URI access counts, and connection lifespans.
3. **GeoIP / Context Service:** Enriches authentication source IPs with distance estimates from the user's historical
   baseline location.

A lightweight telemetry aggregator or SIEM pipeline collects these streams into a normalized 9-dimensional session
vector with a privilege routing flag (`is_privileged`), which is evaluated against the dual autoencoders in real time.

```mermaid
graph TD
    subgraph Multi-Source Telemetry Ingestion
        KC[Keycloak IAM Broker] -->|Auth events, LOGIN_ERROR, Roles| AGG[Telemetry Collector / SIEM]
        GW[Reverse Proxy / API Gateway] -->|Data transfer MB, Requests, URIs| AGG
        GEO[GeoIP Context Provider] -->|Distance from baseline km| AGG
    end

    subgraph Anomaly Finder Engine
        AGG -->|Raw Session Vector + is_privileged| PRE[Preprocess & Feature Engineering]
        PRE -->|11D Standardized Vector| ROUTE{is_privileged?}
        ROUTE -->|false| M_STD[Standard Model / ONNX]
        ROUTE -->|true| M_PRIV[Privileged Model / ONNX]
        M_STD --> EVAL[Reconstruction MSE & Attribution]
        M_PRIV --> EVAL
        EVAL --> DECISION[Anomaly Alert & Top Signal]
    end
```

---

## 2. Telemetry Mapping Matrix

The engine consumes 9 continuous raw telemetry features and 1 boolean routing flag (`is_privileged`). The table below
outlines how Keycloak event records and API gateway metrics map directly to the engine's contract:

| Raw Feature               | Code Identifier         | Type                    | Source System              | Extraction & Aggregation Logic                                                         |
|:--------------------------|:------------------------|:------------------------|:---------------------------|:---------------------------------------------------------------------------------------|
| **Hour of Day**           | `hour`                  | `float` (0.0–23.0)      | Keycloak / Gateway         | UTC hour extracted from authentication or request timestamp.                           |
| **Day of Week**           | `day_of_week`           | `float` (0.0–6.0)       | Keycloak / Gateway         | UTC day of week (0 = Monday, 6 = Sunday) from session start.                           |
| **Geolocation Distance**  | `geo_distance`          | `float` (≥ 0.0)         | GeoIP Provider / Auth Log  | Distance in kilometers between login source IP coordinates and user baseline centroid. |
| **Session Duration**      | `session_duration`      | `float` (≥ 0.0)         | Keycloak / Proxy           | Total active token lifespan or active session duration in seconds.                     |
| **Resource Access Count** | `resource_access_count` | `float` (≥ 0.0)         | Gateway / IAM Tokens       | Distinct target OAuth clients, scopes, or protected API endpoints touched.             |
| **Failed Login Count**    | `failed_login_count`    | `float` (≥ 0.0)         | Keycloak Events            | Count of `LOGIN_ERROR` events associated with user/IP in the preceding rolling window. |
| **Data Transfer Volume**  | `data_transfer_mb`      | `float` (≥ 0.0)         | Reverse Proxy / WAF        | Aggregated network egress and ingress payload volume in megabytes (MB) during session. |
| **Concurrent Sessions**   | `concurrent_sessions`   | `float` (≥ 0.0)         | Keycloak Admin API         | Number of active concurrent realm sessions for the user at evaluation time.            |
| **Action Count**          | `action_count`          | `float` (≥ 0.0)         | Keycloak + Gateway         | Total interactions (Keycloak token refreshes, user info requests, and API calls).      |
| **Privileged Routing**    | `is_privileged`         | `bool` (`true`/`false`) | Keycloak User/Client Roles | Set to `true` if user possesses `admin`, `realm-management`, or sensitive roles.       |

---

## 3. End-to-End Evaluation Workflow

### 3.1 Session Vector Construction

When evaluating a session, the ingestion service constructs a JSON payload conforming to `SessionSchema`:

```json
{
  "hour": 14.0,
  "day_of_week": 2.0,
  "geo_distance": 15.0,
  "session_duration": 1800.0,
  "resource_access_count": 12.0,
  "failed_login_count": 0.0,
  "data_transfer_mb": 15.0,
  "concurrent_sessions": 1.0,
  "action_count": 45.0,
  "is_privileged": false
}
```

### 3.2 Real-Time REST Scoring (`POST /score`)

The payload is dispatched to the FastAPI microservice:

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "hour": 14.0,
    "day_of_week": 2.0,
    "geo_distance": 15.0,
    "session_duration": 1800.0,
    "resource_access_count": 12.0,
    "failed_login_count": 0.0,
    "data_transfer_mb": 15.0,
    "concurrent_sessions": 1.0,
    "action_count": 45.0,
    "is_privileged": false
  }'
```

#### Typical Normal Response (`200 OK`)

```json
{
  "is_anomaly": false,
  "anomaly_score": 0.284512,
  "threshold": 1.003935,
  "top_signal": "session_duration",
  "top_signal_attribution": 0.185,
  "per_feature_attribution": {
    "sin_hour": 0.021,
    "cos_hour": 0.015,
    "sin_day": 0.008,
    "cos_day": 0.007,
    "log_geo_distance": 0.035,
    "session_duration": 0.185,
    "resource_access_count": 0.042,
    "failed_login_count": 0.004,
    "data_transfer_mb": 0.052,
    "concurrent_sessions": 0.012,
    "action_count": 0.061
  },
  "model_used": "standard"
}
```

### 3.3 Privileged Anomaly Detection Example

For administrative sessions exhibiting suspicious off-hours activity, excessive credential failures, and abnormal data
transfers:

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{
    "hour": 3.0,
    "day_of_week": 6.0,
    "geo_distance": 9000.0,
    "session_duration": 120.0,
    "resource_access_count": 500.0,
    "failed_login_count": 20.0,
    "data_transfer_mb": 15000.0,
    "concurrent_sessions": 1.0,
    "action_count": 800.0,
    "is_privileged": true
  }'
```

#### Anomaly Alert Response (`200 OK`)

```json
{
  "is_anomaly": true,
  "anomaly_score": 14.82315,
  "threshold": 1.101579,
  "top_signal": "failed_login_count",
  "top_signal_attribution": 0.428,
  "per_feature_attribution": {
    "sin_hour": 0.092,
    "cos_hour": 0.081,
    "sin_day": 0.054,
    "cos_day": 0.048,
    "log_geo_distance": 0.285,
    "session_duration": 0.031,
    "resource_access_count": 0.215,
    "failed_login_count": 0.428,
    "data_transfer_mb": 0.385,
    "concurrent_sessions": 0.015,
    "action_count": 0.312
  },
  "model_used": "privileged"
}
```

---

## 4. JVM & Embedded ONNX Microservice Execution

For sub-100ms latency without network hops between Keycloak event listeners and the inference engine, the models can be
embedded directly within JVM applications using Microsoft's ONNX Runtime Java API
(`com.microsoft.onnxruntime:onnxruntime`).

1. Export trained models to ONNX using `python scripts/export_onnx.py`.
2. Load `models/model_standard.onnx` or `models/model_privileged.onnx` into the Keycloak Event Listener SPI.
3. Compute feature transformations (cyclic sine/cosine, `log1p`, and Z-score standardization from `models/scalers.json`)
   in Java before invoking the session tensor:

```java
// Java / Keycloak Event Listener pseudocode
float[] engineeredVector = Preprocessor.transform(rawSession);
try (OrtSession.Result result = ortSession.run(Collections.singletonMap("input", OrtSession.createTensor(env, engineeredVector)))) {
    float[] reconstructed = (float[]) result.get(0).getValue();
    float mse = computeMSE(engineeredVector, reconstructed);
    if (mse > threshold) {
        triggerSecurityChallenge(userSession, mse);
    }
}
```

---

## 5. Security & MDR Compliance Rationale

- **Population Segregation:** Admin and standard user profiles exhibit distinct behavioral baselines. Routing via
  `is_privileged` prevents standard user baselines from masking privileged account anomalies.
- **Root-Cause Explainability:** Per-feature attribution (`top_signal` and `per_feature_attribution`) provides SOC
  analysts with actionable context (e.g. distinguishing an IP geolocation anomaly from an abnormal data exfiltration
  burst) to satisfy regulatory Managed Detection and Response (MDR) requirements.

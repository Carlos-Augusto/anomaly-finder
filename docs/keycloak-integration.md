# Keycloak Anomaly Detector SPI — Integration & Deployment Guide

This guide details the architecture, deployment, configuration, and verification procedures for the **Keycloak Anomaly Detector SPI Plugin** (`plugins.anomalydetector`).

---

## 1. Architecture Overview

The plugin integrates unsupervised deep learning anomaly detection directly into the Keycloak identity and access management lifecycle.

```
                                Keycloak JVM Runtime
                       ┌─────────────────────────────────────┐
                       │   Authentication & Admin Events     │
                       │ (LOGIN, LOGIN_ERROR, REFRESH_TOKEN) │
                       └──────────────────┬──────────────────┘
                                          │
                                          ▼
                       ┌─────────────────────────────────────┐
                       │ plugins.anomalydetector.            │
                       │   AnomalyEventListenerProvider      │
                       └──────────────────┬──────────────────┘
                                          │
                                          ▼
                       ┌─────────────────────────────────────┐
                       │ KeycloakSessionFeatureExtractor     │
                       │ (11-D Cyclic & Log Feature Pipeline)│
                       └──────────────────┬──────────────────┘
                                          │
                     ┌────────────────────┴────────────────────┐
                     │                                         │
        Mode A: Asynchronous REST                  Mode B: Embedded ONNX
                     ▼                                         ▼
   ┌───────────────────────────────────┐     ┌───────────────────────────────────┐
   │ plugins.anomalydetector.service.  │     │ plugins.anomalydetector.service.  │
   │        RestAnomalyClient          │     │    EmbeddedOnnxAnomalyClient      │
   │  (Non-blocking HTTP /score)       │     │   (In-Process ONNX Runtime Java)  │
   └─────────────────┬─────────────────┘     └─────────────────┬─────────────────┘
                     │                                         │
                     ▼                                         ▼
   ┌───────────────────────────────────┐     ┌───────────────────────────────────┐
   │     FastAPI Microservice          │     │  Local Models & Scalers           │
   │   (admin/api.py :8000/score)      │     │  (models/*.onnx, scalers.json)    │
   └─────────────────┬─────────────────┘     └─────────────────┬─────────────────┘
                     │                                         │
                     └────────────────────┬────────────────────┘
                                          │
                                          ▼
                       ┌─────────────────────────────────────┐
                       │ plugins.anomalydetector.service.    │
                       │        AnomalyAlertHandler          │
                       └──────────────────┬──────────────────┘
                                          │
                     ┌────────────────────┴────────────────────┐
                     ▼                                         ▼
       Structured Security Audit Log             Keycloak User Session Notes
       (WARN / MDR Attribution Log)            (ANOMALY_VERDICT, ERROR, SIGNAL)
```

### Key Capabilities
- **Fail-Open Resilience**: Event processing is wrapped in non-blocking execution boundaries. If inference services experience transient network or hardware faults, user authentication completes without degradation.
- **Dual Inference Topologies**:
  - **Mode A (REST Microservice)**: Stateless, horizontally scalable microservice deployment with socket timeouts and connection pooling.
  - **Mode B (Embedded ONNX)**: In-process `<2ms` inference via `ai.onnxruntime:onnxruntime` for air-gapped or edge installations.
- **Explainability & Attribution (MDR)**: Decomposes reconstruction error into per-feature MSE and logs the root-cause anomalous signal (`top_signal`).
- **Thread-Safe Session Tagging**: Off-thread session note updates run inside managed Keycloak transactions (`KeycloakModelUtils.runJobInTransaction`).

---

## 2. 11-Dimensional Feature Contract (ADR-010)

The plugin extracts and engineers raw event telemetry into the 11-dimensional model input vector:

| #  | Engineered Feature      | Mathematical Transformation                            | Description                                              |
|----|-------------------------|--------------------------------------------------------|----------------------------------------------------------|
| 1  | `sin_hour`              | $\sin\left(\frac{2\pi \cdot \text{hour}}{24.0}\right)$ | Cyclic time of day representation                        |
| 2  | `cos_hour`              | $\cos\left(\frac{2\pi \cdot \text{hour}}{24.0}\right)$ | Cyclic time of day representation                        |
| 3  | `sin_day`               | $\sin\left(\frac{2\pi \cdot \text{day}}{7.0}\right)$   | Cyclic day of week (Monday=0 .. Sunday=6)                |
| 4  | `cos_day`               | $\cos\left(\frac{2\pi \cdot \text{day}}{7.0}\right)$   | Cyclic day of week                                       |
| 5  | `log_geo_distance`      | $\ln(1.0 + \max(0.0, \text{geo\_distance}))$           | Heavy-tailed distance compression (km)                   |
| 6  | `session_duration`      | $\max(0.0, \text{duration})$                           | Elapsed session time in seconds                          |
| 7  | `resource_access_count` | $\max(0.0, \text{count})$                              | Number of sensitive resources accessed                   |
| 8  | `failed_login_count`    | $\max(0.0, \text{count})$                              | Pre-session failed login attempts                        |
| 9  | `data_transfer_mb`      | $\max(0.0, \text{mb})$                                 | Total volume of data transferred (MB)                    |
| 10 | `concurrent_sessions`   | $\max(1.0, \text{sessions})$                           | Active concurrent sessions for the user                  |
| 11 | `action_count`          | $\max(0.0, \text{actions})$                            | Total IAM / administrative actions executed              |
| —  | `is_privileged`         | Role evaluation                                        | Routing flag (`true` if user has configured admin roles) |

---

## 3. Configuration Reference

Configuration can be set via environment variables or Keycloak Admin Console SPI properties:

| Property Key          | Environment Variable                     | Default Value                      | Description                                                 |
|-----------------------|------------------------------------------|------------------------------------|-------------------------------------------------------------|
| `mode`                | `ANOMALY_DETECTOR_MODE`                  | `rest`                             | Inference execution mode: `rest` or `embedded`.             |
| `apiUrl`              | `ANOMALY_DETECTOR_API_URL`               | `http://anomaly-finder:8000/score` | REST scoring URL (`/score`).                                |
| `timeoutMs`           | `ANOMALY_DETECTOR_TIMEOUT_MS`            | `500`                              | REST client socket timeout in milliseconds.                 |
| `failOpen`            | `ANOMALY_DETECTOR_FAIL_OPEN`             | `true`                             | When `true`, scoring errors allow logins to succeed.        |
| `privilegedRoles`     | `ANOMALY_DETECTOR_PRIVILEGED_ROLES`      | `admin,realm-admin,superuser`      | Comma-delimited roles triggering privileged model baseline. |
| `modelStandardPath`   | `ANOMALY_DETECTOR_MODEL_STANDARD_PATH`   | `models/model_standard.onnx`       | Path to standard ONNX autoencoder model.                    |
| `modelPrivilegedPath` | `ANOMALY_DETECTOR_MODEL_PRIVILEGED_PATH` | `models/model_privileged.onnx`     | Path to privileged ONNX autoencoder model.                  |
| `thresholdsPath`      | `ANOMALY_DETECTOR_THRESHOLDS_PATH`       | `models/thresholds.json`           | Path to calibrated 99th percentile thresholds.              |
| `scalersPath`         | `ANOMALY_DETECTOR_SCALERS_PATH`          | `models/scalers.json`              | Path to continuous feature scaler statistics.               |

---

## 4. Local Deployment with Docker Compose

### Prerequisites
- Docker & Docker Compose
- Java 21+ & Maven 3.9+
- Python 3.12+ (optional for local testing)

### Step 1: Package the Keycloak Plugin
Build the SPI provider JAR:
```bash
mvn -f keycloak-plugins/pom.xml clean package
```
This produces `keycloak-plugins/target/keycloak-plugins-1.0.0-SNAPSHOT.jar`.

### Step 2: Launch Docker Compose Services
Start the Keycloak IAM instance and the `anomaly-finder` microservice:
```bash
docker compose -f docker-compose.keycloak.yml up -d --build
```

### Pre-Configured Test Accounts (`anomaly-realm`)
The Docker Compose harness automatically imports `keycloak-config/anomaly-realm-realm.json`:

| Username          | Password           | Realm Roles            | Model Group Routed                    |
|-------------------|--------------------|------------------------|---------------------------------------|
| `standard_user`   | `password123`      | `user`                 | Standard Model (`model_standard`)     |
| `privileged_user` | `adminpassword123` | `admin`, `realm-admin` | Privileged Model (`model_privileged`) |

---

## 5. End-to-End Verification & Health Checks

### Check Microservice Health
```bash
curl -s http://localhost:8000/health | jq
```
Expected output:
```json
{
  "status": "healthy",
  "engine": "ONNX",
  "threshold_standard": 1.003935,
  "threshold_privileged": 1.101580
}
```

### Check Keycloak Server Readiness
```bash
curl -s http://localhost:8080/health/ready
```

### Test User Authentication via OIDC Direct Access Grants
Obtain an access token for `standard_user`:
```bash
curl -s -X POST http://localhost:8080/realms/anomaly-realm/protocol/openid-connect/token \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "grant_type=password" \
  -d "client_id=anomaly-client" \
  -d "username=standard_user" \
  -d "password=password123" | jq
```

Obtain an access token for `privileged_user`:
```bash
curl -s -X POST http://localhost:8080/realms/anomaly-realm/protocol/openid-connect/token \
  -H "Content-Type: application/x-www-form-urlencoded" \
  -d "grant_type=password" \
  -d "client_id=anomaly-client" \
  -d "username=privileged_user" \
  -d "password=adminpassword123" | jq
```

### Inspect Keycloak Anomaly Logs
View Keycloak server logs to verify event interception, model routing, and anomaly scoring:
```bash
docker logs keycloak-iam | grep -E "(plugins.anomalydetector|SECURITY_AUDIT_ANOMALY)"
```

Expected normal login log (note: user is represented by an internal Keycloak UUID):
```
INFO  [plugins.anomalydetector.AnomalyEventListenerProvider] Intercepted LOGIN event for user 'd8f1e...' in realm 'anomaly-realm' (ip=127.0.0.1)
INFO  [plugins.anomalydetector.service.AnomalyAlertHandler] [ANOMALY-EVALUATED] Session evaluated as NORMAL for user 'd8f1e...' in realm 'anomaly-realm': model_group=standard, error=0.1245, threshold=1.0039
```

When an anomaly is detected, Keycloak emits structured security audit and warning logs:
```
WARN  [SECURITY_AUDIT_ANOMALY] [MDR-ANOMALY-ALERT] user_id=d8f1e... realm_id=anomaly-realm session_id=sess-123 ip=198.51.100.1 model_group=standard reconstruction_error=1.452000 threshold=1.003935 top_signal=log_geo_distance top_signal_error=7.907045 event_type=LOGIN attribution={log_geo_distance=7.907045, ...}
WARN  [plugins.anomalydetector.service.AnomalyAlertHandler] [ANOMALY-DETECTED] Behavioral anomaly detected for user 'd8f1e...' in realm 'anomaly-realm': model_group=standard, top_signal=log_geo_distance, error=1.4520 (threshold=1.0039)
```

---

## 6. Testing Quality Gates & Validation Strategy

The project provides dual-level validation spanning static SPI quality gates and live container integration:

### 1. Java Quality Gate (Spotless + PMD + Unit Tests)
```bash
mvn -f keycloak-plugins/pom.xml clean verify
```
Runs the full Java verification suite:
- Spotless code format checking.
- PMD static code analysis.
- JUnit 5 & Mockito unit tests verifying SPI factory lifecycle, event interception, feature extraction, fail-open resilience, and dual-mode client scoring.

### 2. Python Integration & Unit Tests
```bash
PYTHONPATH=. pytest tests/
```

### 3. Dedicated Keycloak Integration Suite (`tests/test_keycloak_integration.py`)
```bash
PYTHONPATH=. pytest tests/test_keycloak_integration.py -v
```
- **Automated Offline / CI Checks**:
  - `test_docker_compose_specification_and_wiring`: Validates compose configuration, provider volume mounts, model paths, and environment settings.
  - `test_keycloak_realm_configuration_integrity`: Validates realm definition, `anomaly-detector` event listener registration, standard and privileged roles, and test users.
  - `test_keycloak_spi_registration_and_manifest`: Validates SPI ServiceLoader manifest and Maven POM configuration.
  - `test_fastapi_rest_contract_parity`: Validates FastAPI `/score` and `/health` contract against Keycloak's `RestAnomalyClient` schema.
- **Live Container E2E Validation** (executed automatically when Keycloak container is reachable at `http://localhost:8080` or `$KEYCLOAK_URL`):
  - Direct Access Grant authentication for `standard_user` and `privileged_user`.
  - Verification of `LOGIN` event interception and standard vs. privileged model routing.
  - Interception of `LOGIN_ERROR` events and emission of `[MDR-ANOMALY-ALERT]` security logs.

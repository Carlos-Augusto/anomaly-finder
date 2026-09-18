# Keycloak Anomaly Detector SPI Plugin

The **Keycloak Anomaly Detector SPI Plugin** (`plugins.anomalydetector`) integrates real-time behavioral anomaly scoring directly into the Keycloak authentication lifecycle using the standard `EventListenerProvider` SPI interface.

Adhering strictly to [GUIDELINES-Keycloak-plugins.md](../../../../../GUIDELINES-Keycloak-plugins.md) and `docs/adr/ADR-010-Feature-Definitions.md`, the plugin captures session telemetry on authentication events, transforms raw telemetry into an 11-dimensional engineered vector, scores sessions for abnormal behavior via dual execution paths (asynchronous REST or embedded ONNX Runtime), and records security audit trails for Managed Detection and Response (MDR) compliance.

---

## Architecture & Dual-Mode Execution

```
Keycloak Authentication Event
          │
          ▼
plugins.anomalydetector.AnomalyEventListenerProvider
          │
          ▼
KeycloakSessionFeatureExtractor (11-D feature engineering)
          │
          ├── Mode A: Asynchronous REST Client (Default) ──► FastAPI /score
          └── Mode B: Embedded ONNX Runtime (In-Process) ──► ai.onnxruntime (models/*.onnx)
          │
          ▼
AnomalyAlertHandler ──► Structured Security Audit Logging (WARN / MDR telemetry)
```

1. **Mode A: Asynchronous REST (`mode=rest`)** *(Default)*:
   - Offloads scoring to the `anomaly-finder` FastAPI microservice (`POST http://anomaly-finder:8000/score`).
   - Executes asynchronously with connection pooling and strict socket timeouts ($\le 200\text{ms}$).
   - Keycloak JVM remains lightweight and stateless with zero native C++ dependencies.

2. **Mode B: Embedded ONNX (`mode=embedded`)**:
   - Executes in-process scoring via `ai.onnxruntime.OrtEnvironment`.
   - Loads `models/model_standard.onnx` and `models/model_privileged.onnx` directly within the Keycloak JVM.
   - Ultra-low latency ($\le 2\text{ms}$) suitable for air-gapped or single-container edge topologies.

---

## Configuration Properties & Environment Variables

Configuration can be supplied via Keycloak Admin Console Event Listener configuration or via container environment variables:

| Admin Property Key | Environment Variable | Default Value | Description |
| :--- | :--- | :--- | :--- |
| `mode` | `ANOMALY_DETECTOR_MODE` | `rest` | Execution mode: `rest` or `embedded`. |
| `apiUrl` | `ANOMALY_DETECTOR_API_URL` | `http://anomaly-finder:8000/score` | FastAPI REST scoring endpoint (`/score`). |
| `timeoutMs` | `ANOMALY_DETECTOR_TIMEOUT_MS` | `200` | REST socket timeout in milliseconds. |
| `failOpen` | `ANOMALY_DETECTOR_FAIL_OPEN` | `true` | Fail-open resilience: login succeeds if scoring fails. |
| `privilegedRoles` | `ANOMALY_DETECTOR_PRIVILEGED_ROLES` | `admin,realm-admin,superuser` | Comma-delimited roles triggering privileged model routing. |
| `modelStandardPath` | `ANOMALY_DETECTOR_MODEL_STANDARD_PATH` | `models/model_standard.onnx` | File path to standard ONNX model. |
| `modelPrivilegedPath` | `ANOMALY_DETECTOR_MODEL_PRIVILEGED_PATH` | `models/model_privileged.onnx` | File path to privileged ONNX model. |
| `thresholdsPath` | `ANOMALY_DETECTOR_THRESHOLDS_PATH` | `models/thresholds.json` | File path to threshold definitions. |
| `scalersPath` | `ANOMALY_DETECTOR_SCALERS_PATH` | `models/scalers.json` | File path to scaler statistics definitions. |

---

## Behavioral Feature Contract (ADR-010)

The plugin extracts and computes the 11 engineered features:
1. `sin_hour`, `cos_hour` (Period $T = 24.0$)
2. `sin_day`, `cos_day` (Period $T = 7.0$)
3. `log_geo_distance` ($\ln(1 + \max(0, \text{geo\_distance}))$)
4. `session_duration` (Seconds)
5. `resource_access_count`
6. `failed_login_count`
7. `data_transfer_mb`
8. `concurrent_sessions`
9. `action_count`
10. `is_privileged` (Routing flag derived from user realm/client roles)

---

## Building and Packaging

Run Maven to compile, verify PMD rules, format with Spotless, and execute unit tests:

```bash
mvn clean verify
```

The resulting JAR artifact (`target/keycloak-plugins-1.0.0-SNAPSHOT.jar`) can be copied or mounted into `/opt/keycloak/providers/` in Keycloak 26+ Quarkus containers (such as 26.7.4 with Java 21+).

---

## Service Provider Interface (SPI) Registration

Registered under `META-INF/services/org.keycloak.events.EventListenerProviderFactory`:
```
plugins.anomalydetector.AnomalyEventListenerFactory
```
Provider ID: `anomaly-detector`

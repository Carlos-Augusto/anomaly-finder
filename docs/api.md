# REST API Documentation & Endpoints

The Identity and Access Management (IAM) Behavioral Anomaly Detection System includes a FastAPI microservice (`src/anomaly_finder/api/api.py`) exposing
REST endpoints for health monitoring, threshold inspection, single-session scoring, and batch evaluation with full
explainability attribution.

Interactive OpenAPI documentation is available when running the server:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

---

## Starting the Server

```bash
uvicorn anomaly_finder.api.api:app --host 0.0.0.0 --port 8000
```

---

## Endpoints Summary

| Method | Endpoint       | Description                                                                |
|--------|----------------|----------------------------------------------------------------------------|
| `GET`  | `/health`      | Service health status, active engine (`ONNX`, Open Neural Network Exchange, or `PyTorch`), and thresholds |
| `GET`  | `/thresholds`  | Configured 99th percentile anomaly thresholds                              |
| `POST` | `/score`       | Real-time scoring and explainability for a single session                  |
| `POST` | `/score/batch` | Batch scoring and explainability for multiple sessions                     |

---

## Endpoint Details

### 1. Health Check (`GET /health`)

Checks the service operational status, current inference runtime engine (`ONNX` or `PyTorch`), and active anomaly
thresholds.

#### Request

```bash
curl -X GET http://localhost:8000/health
```

#### Example Response (`200 OK`)

```json
{
  "status": "healthy",
  "engine": "ONNX",
  "threshold_standard": 1.003935,
  "threshold_privileged": 1.101579
}
```

---

### 2. Anomaly Thresholds (`GET /thresholds`)

Retrieves the calibrated 99th percentile reconstruction error thresholds for both Standard and Privileged user models.

#### Request

```bash
curl -X GET http://localhost:8000/thresholds
```

#### Example Response (`200 OK`)

```json
{
  "threshold_standard": 1.003935,
  "threshold_privileged": 1.101579
}
```

---

### 3. Score Single Session (`POST /score`)

Scores an individual IAM session in real time. The request is dynamically routed to the Standard or Privileged
autoencoder based on the `is_privileged` flag.

#### Input Schema (`SessionSchema`)

| Field                   | Type    | Constraints             | Description                                               |
|-------------------------|---------|-------------------------|-----------------------------------------------------------|
| `hour`                  | `float` | `0 <= hour < 24`            | Hour of the day                                    |
| `day_of_week`           | `float` | `0.0 - 6.0`             | Day of the week (0 = Monday, 6 = Sunday)                  |
| `geo_distance`          | `float` | `≥ 0.0`                 | Geolocation distance from user's typical baseline (km)    |
| `session_duration`      | `float` | `≥ 0.0`                 | Total session duration in seconds                         |
| `resource_access_count` | `float` | `≥ 0.0`                 | Number of sensitive resources accessed                    |
| `failed_login_count`    | `float` | `≥ 0.0`                 | Number of failed authentication attempts prior to session |
| `data_transfer_mb`      | `float` | `≥ 0.0`                 | Total data volume transferred during session (MB)         |
| `concurrent_sessions`   | `float` | `≥ 0.0` (default `1.0`) | Number of concurrent active sessions                      |
| `action_count`          | `float` | `≥ 0.0`                 | Total API / IAM operations executed                       |
| `is_privileged`         | `bool`  | default `false`         | Routes to Standard (`false`) or Privileged (`true`) model |

#### Example Request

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

#### Example Response (`200 OK`)

```json
{
  "is_anomaly": false,
  "reconstruction_error": 0.022760,
  "threshold": 1.003935,
  "model_group": "standard",
  "top_signal": "session_duration",
  "top_signal_error": 0.112786,
  "feature_attribution": {
    "sin_hour": 0.005123,
    "cos_hour": 0.008451,
    "sin_day": 0.001243,
    "cos_day": 0.003112,
    "log_geo_distance": 0.012543,
    "session_duration": 0.112786,
    "resource_access_count": 0.045120,
    "failed_login_count": 0.000102,
    "data_transfer_mb": 0.023410,
    "concurrent_sessions": 0.001190,
    "action_count": 0.037280
  }
}
```

---

### 4. Score Batch Sessions (`POST /score/batch`)

Scores a batch of IAM sessions concurrently, returning anomaly decisions and per-feature attribution for each session.

#### Input Schema (`BatchSessionSchema`)

```json
{
  "sessions": [
    {
      /* SessionSchema */
    },
    {
      /* SessionSchema */
    }
  ]
}
```

#### Example Request

```bash
curl -X POST http://localhost:8000/score/batch \
  -H "Content-Type: application/json" \
  -d '{
    "sessions": [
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
      },
      {
        "hour": 3.0,
        "day_of_week": 6.0,
        "geo_distance": 9000.0,
        "session_duration": 120.0,
        "resource_access_count": 500.0,
        "failed_login_count": 20.0,
        "data_transfer_mb": 15000.0,
        "concurrent_sessions": 8.0,
        "action_count": 800.0,
        "is_privileged": true
      }
    ]
  }'
```

#### Example Response (`200 OK`)

```json
[
  {
    "is_anomaly": false,
    "reconstruction_error": 0.02276,
    "threshold": 1.003935,
    "model_group": "standard",
    "top_signal": "session_duration",
    "top_signal_error": 0.112786,
    "feature_attribution": {
      "sin_hour": 0.005123,
      "cos_hour": 0.008451,
      "sin_day": 0.001243,
      "cos_day": 0.003112,
      "log_geo_distance": 0.012543,
      "session_duration": 0.112786,
      "resource_access_count": 0.04512,
      "failed_login_count": 0.000102,
      "data_transfer_mb": 0.02341,
      "concurrent_sessions": 0.00119,
      "action_count": 0.03728
    }
  },
  {
    "is_anomaly": true,
    "reconstruction_error": 47045.019531,
    "threshold": 1.101579,
    "model_group": "privileged",
    "top_signal": "data_transfer_mb",
    "top_signal_error": 359704.15625,
    "feature_attribution": {
      "sin_hour": 31414.548828,
      "cos_hour": 340.475647,
      "sin_day": 12214.396484,
      "cos_day": 13254.582031,
      "log_geo_distance": 8448.12207,
      "session_duration": 17148.173828,
      "resource_access_count": 35919.792969,
      "failed_login_count": 29142.140625,
      "data_transfer_mb": 359704.15625,
      "concurrent_sessions": 6394.702148,
      "action_count": 3514.164307
    }
  }
]
```

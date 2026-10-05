# Admin CLI Documentation

The IAM Behavioral Anomaly Detection System includes a command-line interface (`src/anomaly_finder/cli/main.py`) for evaluating individual
user sessions, inspecting reconstruction errors, and generating regulatory (MDR) explainability reports in terminal or
JSON formats.

---

## Usage

```bash
python -m anomaly_finder.cli.main [OPTIONS]
```

---

## Command-Line Arguments

| Option                  | Type    | Default  | Description                                                  |
|-------------------------|---------|----------|--------------------------------------------------------------|
| `--hour`                | `float` | `14.0`   | Hour of the day (`0.0` – `23.0`)                             |
| `--day`                 | `float` | `2.0`    | Day of the week (`0.0` = Monday, `6.0` = Sunday)             |
| `--geo-distance`        | `float` | `15.0`   | Geolocation distance from typical user baseline in km        |
| `--duration`            | `float` | `1800.0` | Total session duration in seconds                            |
| `--resources`           | `float` | `12.0`   | Number of sensitive resources accessed                       |
| `--failed-logins`       | `float` | `0.0`    | Pre-session failed login attempts                            |
| `--data-transfer`       | `float` | `15.0`   | Total data transferred in megabytes (MB)                     |
| `--concurrent-sessions` | `float` | `1.0`    | Number of concurrent active sessions                         |
| `--actions`             | `float` | `45.0`   | Total number of IAM / API actions executed                   |
| `--privileged`          | flag    | `False`  | Score session against the Privileged User autoencoder        |
| `--use-onnx`            | flag    | `False`  | Execute inference via ONNX Runtime instead of native PyTorch |
| `--json`                | flag    | `False`  | Output results formatted as a raw JSON payload               |

---

## Examples

### 1. Normal Standard User Session

```bash
python -m anomaly_finder.cli.main --hour 14 --day 2 --geo-distance 15 --duration 1800 --resources 12 --failed-logins 0 --data-transfer 15 --concurrent-sessions 1 --actions 45
```

**Example Terminal Output:**

```
==========================================
      IAM SESSION ANOMALY REPORT          
==========================================
User Privilege Group  : STANDARD
Reconstruction Error  : 0.022760
Dynamic 99% Threshold : 1.003935
Anomaly Verdict       : ✅ NORMAL SESSION
------------------------------------------
Per-Feature Reconstruction Error Breakdown (MDR Explainability):
  - session_duration       : 0.112786 █
  - resource_access_count  : 0.045120 
  - action_count           : 0.037280 
  - data_transfer_mb       : 0.023410 
  - log_geo_distance       : 0.012543 
  - cos_hour               : 0.008451 
  - sin_hour               : 0.005123 
  - cos_day                : 0.003112 
  - sin_day                : 0.001243 
  - concurrent_sessions    : 0.001190 
  - failed_login_count     : 0.000102 
==========================================
```

---

### 2. Anomalous Privileged Account Session (Off-hours, High Geolocation, Large Data Transfer)

```bash
python -m anomaly_finder.cli.main --privileged --hour 3 --day 6 --geo-distance 9000 --duration 120 --resources 500 --failed-logins 20 --data-transfer 15000 --actions 800
```

**Example Terminal Output:**

```
==========================================
      IAM SESSION ANOMALY REPORT          
==========================================
User Privilege Group  : PRIVILEGED
Reconstruction Error  : 47045.019531
Dynamic 99% Threshold : 1.101579
Anomaly Verdict       : 🚨 ANOMALY DETECTED
------------------------------------------
Per-Feature Reconstruction Error Breakdown (MDR Explainability):
  - data_transfer_mb       : 359704.156250 ██████████████████████████████
  - resource_access_count  : 35919.792969 ██████████████████████████████
  - sin_hour               : 31414.548828 ██████████████████████████████
  - failed_login_count     : 29142.140625 ██████████████████████████████
  - session_duration       : 17148.173828 ██████████████████████████████
  - cos_day                : 13254.582031 ██████████████████████████████
  - sin_day                : 12214.396484 ██████████████████████████████
  - log_geo_distance       : 8448.122070 ██████████████████████████████
  - concurrent_sessions    : 6394.702148 ██████████████████████████████
  - action_count           : 3514.164307 ██████████████████████████████
  - cos_hour               : 340.475647 ██████████████████████████████
==========================================
```

---

### 3. Machine-Readable JSON Output

```bash
python -m anomaly_finder.cli.main --hour 14 --day 2 --geo-distance 15 --duration 1800 --json
```

**Example JSON Response:**

```json
{
  "is_anomaly": false,
  "reconstruction_error": 0.022760,
  "threshold": 1.003935,
  "is_privileged": false,
  "model_group": "standard",
  "top_signal": "session_duration",
  "top_signal_error": 0.112786,
  "feature_attribution": {
    "session_duration": 0.112786,
    "resource_access_count": 0.045120,
    "action_count": 0.037280,
    "data_transfer_mb": 0.023410,
    "log_geo_distance": 0.012543,
    "cos_hour": 0.008451,
    "sin_hour": 0.005123,
    "cos_day": 0.003112,
    "sin_day": 0.001243,
    "concurrent_sessions": 0.001190,
    "failed_login_count": 0.000102
  }
}
```

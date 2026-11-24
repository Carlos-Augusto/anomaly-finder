"""Unit tests for FastAPI REST API endpoints."""

from fastapi.testclient import TestClient

from anomaly_finder.api.api import app

client = TestClient(app)


def test_healthcheck():
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "threshold_standard" in data
    assert "threshold_privileged" in data


def test_thresholds_endpoint():
    response = client.get("/thresholds")
    assert response.status_code == 200
    data = response.json()
    assert "threshold_standard" in data
    assert "threshold_privileged" in data


def test_score_single_session_api():
    payload = {
        "hour": 14.0,
        "day_of_week": 2.0,
        "geo_distance": 15.0,
        "session_duration": 1800.0,
        "resource_access_count": 12.0,
        "failed_login_count": 0.0,
        "data_transfer_mb": 15.0,
        "concurrent_sessions": 1.0,
        "action_count": 45.0,
        "is_privileged": False,
    }
    response = client.post("/score", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "is_anomaly" in data
    assert "reconstruction_error" in data
    assert "threshold" in data
    assert data["model_group"] == "standard"
    assert data["is_anomaly"] is False
    assert "feature_attribution" in data
    assert len(data["feature_attribution"]) == 11


def test_score_batch_sessions_api():
    sessions = [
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
            "is_privileged": False,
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
            "is_privileged": True,
        },
    ]
    response = client.post("/score/batch", json={"sessions": sessions})
    assert response.status_code == 200
    data = response.json()
    assert len(data) == 2
    assert data[0]["model_group"] == "standard"
    assert data[0]["is_anomaly"] is False
    assert data[1]["model_group"] == "privileged"
    assert data[1]["is_anomaly"] is True


def test_post_body_logging_disabled_by_default(caplog):
    import logging

    payload = {
        "hour": 10.0,
        "day_of_week": 1.0,
        "geo_distance": 5.0,
        "session_duration": 600.0,
        "resource_access_count": 3.0,
        "failed_login_count": 0.0,
        "data_transfer_mb": 2.0,
        "concurrent_sessions": 1.0,
        "action_count": 10.0,
        "is_privileged": False,
    }
    with caplog.at_level(logging.INFO, logger="anomaly_finder.api"):
        response = client.post("/score", json=payload)
        assert response.status_code == 200
        assert not any("Incoming POST /score body:" in record.message for record in caplog.records)


def test_post_body_logging_enabled(monkeypatch, caplog):
    import logging

    monkeypatch.setattr("anomaly_finder.api.api.LOG_POST_BODY", True)
    payload = {
        "hour": 10.0,
        "day_of_week": 1.0,
        "geo_distance": 5.0,
        "session_duration": 600.0,
        "resource_access_count": 3.0,
        "failed_login_count": 0.0,
        "data_transfer_mb": 2.0,
        "concurrent_sessions": 1.0,
        "action_count": 10.0,
        "is_privileged": False,
    }
    with caplog.at_level(logging.INFO, logger="anomaly_finder.api"):
        response = client.post("/score", json=payload)
        assert response.status_code == 200
        assert any(
            "Incoming POST /score body:" in record.message
            and ('"hour": 10.0' in record.message or '"hour":10.0' in record.message)
            for record in caplog.records
        )


def test_score_hour_range():
    payload = {
        "hour": 23.9,
        "day_of_week": 2.0,
        "geo_distance": 15.0,
        "session_duration": 1800.0,
        "resource_access_count": 12.0,
        "failed_login_count": 0.0,
        "data_transfer_mb": 15.0,
        "action_count": 45.0,
    }
    assert client.post("/score", json=payload).status_code == 200
    payload["hour"] = 24.0
    assert client.post("/score", json=payload).status_code == 422

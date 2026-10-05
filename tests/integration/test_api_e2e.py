"""Integration test for end-to-end API request handling."""

from fastapi.testclient import TestClient
import pytest

from anomaly_finder.api.app import app

client = TestClient(app)


def test_api_e2e_health_and_score_flow(sample_standard_session, sample_privileged_session, sample_anomalous_session):
    # Check health
    health_res = client.get("/health")
    assert health_res.status_code == 200

    # Score standard session
    res_std = client.post("/score", json=sample_standard_session)
    assert res_std.status_code == 200
    std_data = res_std.json()
    assert std_data["model_group"] == "standard"

    # Score privileged session
    res_priv = client.post("/score", json=sample_privileged_session)
    assert res_priv.status_code == 200
    priv_data = res_priv.json()
    assert priv_data["model_group"] == "privileged"

    # Score batch
    batch_res = client.post("/score/batch", json={"sessions": [sample_standard_session, sample_anomalous_session]})
    assert batch_res.status_code == 200
    batch_data = batch_res.json()
    assert len(batch_data) == 2

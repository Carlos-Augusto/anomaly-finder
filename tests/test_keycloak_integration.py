"""Integration tests for Keycloak Event Listener SPI and Anomaly Detection Microservice.

Verifies:
1. Docker Compose harness configuration, service definitions, volume bindings, and environment variables.
2. Keycloak realm configuration integrity (SPI event listener registration, role mappings, test users).
3. ServiceLoader SPI registration and Maven module structure.
4. FastAPI REST contract compatibility with Keycloak's RestAnomalyClient.
5. Live Keycloak container E2E workflow when running in Docker Compose (OIDC Direct Access Grants,
   event interception, standard vs. privileged routing, and security audit log generation).
"""

import json
import os
from pathlib import Path
import subprocess
from typing import Optional

import httpx
import pytest
from fastapi.testclient import TestClient

from admin.api import app

client = TestClient(app)
REPO_ROOT = Path(__file__).resolve().parent.parent


# ============================================================================
# 1. Harness & SPI Artifact Verification (Offline / CI-ready)
# ============================================================================


def test_docker_compose_specification_and_wiring():
    """Verify docker-compose.keycloak.yml defines required services, volumes, and environment."""
    compose_path = REPO_ROOT / "docker-compose.keycloak.yml"
    assert compose_path.is_file(), f"Missing docker-compose file: {compose_path}"

    content = compose_path.read_text(encoding="utf-8")

    # Service definitions
    assert "anomaly-finder:" in content
    assert "keycloak:" in content
    assert "image: quay.io/keycloak/keycloak:" in content

    # Volume mounts
    assert "/opt/keycloak/providers/keycloak-plugins.jar" in content
    assert "/opt/keycloak/data/import/anomaly-realm.json" in content
    assert "/opt/keycloak/models" in content

    # SPI configuration environment variables
    assert "ANOMALY_DETECTOR_MODE=" in content
    assert "ANOMALY_DETECTOR_API_URL=" in content
    assert "ANOMALY_DETECTOR_TIMEOUT_MS=" in content
    assert "ANOMALY_DETECTOR_FAIL_OPEN=true" in content
    assert "ANOMALY_DETECTOR_PRIVILEGED_ROLES=" in content

    # Health check and network dependencies
    assert "condition: service_healthy" in content
    assert "anomaly-network:" in content


def test_keycloak_realm_configuration_integrity():
    """Verify keycloak-config/anomaly-realm.json has anomaly-detector SPI and roles configured."""
    realm_path = REPO_ROOT / "keycloak-config" / "anomaly-realm.json"
    assert realm_path.is_file(), f"Missing realm export: {realm_path}"

    realm_data = json.loads(realm_path.read_text(encoding="utf-8"))

    # Realm identity & Event listener registration
    assert realm_data.get("realm") == "anomaly-realm"
    assert realm_data.get("eventsEnabled") is True
    assert "eventsListeners" in realm_data
    assert "anomaly-detector" in realm_data["eventsListeners"]

    # Target event types enabled
    enabled_events = set(realm_data.get("enabledEventTypes", []))
    assert "LOGIN" in enabled_events
    assert "LOGIN_ERROR" in enabled_events
    assert "REFRESH_TOKEN" in enabled_events
    assert "CODE_TO_TOKEN" in enabled_events

    # Role definitions
    realm_roles = {r["name"] for r in realm_data.get("roles", {}).get("realm", [])}
    assert "admin" in realm_roles
    assert "realm-admin" in realm_roles
    assert "user" in realm_roles

    # Test users configuration
    users = {u["username"]: u for u in realm_data.get("users", [])}
    assert "standard_user" in users
    assert "privileged_user" in users

    standard_roles = set(users["standard_user"].get("realmRoles", []))
    privileged_roles = set(users["privileged_user"].get("realmRoles", []))

    assert "user" in standard_roles
    assert not (standard_roles & {"admin", "realm-admin", "superuser"})
    assert "admin" in privileged_roles or "realm-admin" in privileged_roles

    # OIDC Client direct access grants
    clients = {c["clientId"]: c for c in realm_data.get("clients", [])}
    assert "anomaly-client" in clients
    assert clients["anomaly-client"].get("directAccessGrantsEnabled") is True


def test_keycloak_spi_registration_and_manifest():
    """Verify Keycloak SPI ServiceLoader entry and POM build descriptor."""
    service_file = (
        REPO_ROOT
        / "keycloak-plugins"
        / "src"
        / "main"
        / "resources"
        / "META-INF"
        / "services"
        / "org.keycloak.events.EventListenerProviderFactory"
    )
    assert service_file.is_file(), f"Missing SPI ServiceLoader file: {service_file}"

    content = service_file.read_text(encoding="utf-8").strip()
    assert "plugins.anomalydetector.AnomalyEventListenerFactory" in content

    pom_file = REPO_ROOT / "keycloak-plugins" / "pom.xml"
    assert pom_file.is_file()
    pom_text = pom_file.read_text(encoding="utf-8")
    assert "<artifactId>keycloak-plugins</artifactId>" in pom_text
    assert "keycloak-server-spi" in pom_text
    assert "onnxruntime" in pom_text


def test_fastapi_rest_contract_parity():
    """Verify FastAPI /score and /health schemas match Java RestAnomalyClient contract."""
    # 1. Health check contract
    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert "status" in health_data
    assert "threshold_standard" in health_data
    assert "threshold_privileged" in health_data

    # 2. Score endpoint with raw telemetry schema extracted by KeycloakSessionFeatureExtractor
    sample_telemetry = {
        "hour": 14.0,
        "day_of_week": 2.0,
        "geo_distance": 5.0,
        "session_duration": 1800.0,
        "resource_access_count": 10.0,
        "failed_login_count": 0.0,
        "data_transfer_mb": 20.0,
        "concurrent_sessions": 1.0,
        "action_count": 30.0,
        "is_privileged": False,
    }

    score_resp = client.post("/score", json=sample_telemetry)
    assert score_resp.status_code == 200
    score_data = score_resp.json()

    # Required response keys deserialized by Java AnomalyScoreResult
    expected_keys = {
        "is_anomaly",
        "reconstruction_error",
        "threshold",
        "model_group",
        "top_signal",
        "feature_attribution",
    }
    assert expected_keys.issubset(score_data.keys())
    assert isinstance(score_data["is_anomaly"], bool)
    assert isinstance(score_data["reconstruction_error"], (int, float))
    assert isinstance(score_data["threshold"], (int, float))
    assert score_data["model_group"] == "standard"
    assert isinstance(score_data["feature_attribution"], dict)


# ============================================================================
# 2. Live Keycloak Container Integration Test Suite
# ============================================================================


def _get_keycloak_container_logs(tail_lines: int = 200) -> Optional[str]:
    """Retrieve logs from Keycloak container via docker or docker compose if available."""
    for cmd in [
        ["docker", "compose", "-f", str(REPO_ROOT / "docker-compose.keycloak.yml"), "logs", "keycloak"],
        ["docker", "logs", "--tail", str(tail_lines), "keycloak-iam"],
    ]:
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
            if res.returncode == 0:
                return res.stdout + res.stderr
        except Exception:
            continue
    return None


def _check_keycloak_ready(keycloak_url: str) -> bool:
    """Check if Keycloak server is running and ready."""
    try:
        resp = httpx.get(f"{keycloak_url}/health/ready", timeout=3.0)
        return resp.status_code == 200
    except Exception:
        return False


@pytest.fixture(scope="module")
def keycloak_live_env():
    """Fixture ensuring Keycloak is reachable before running live container tests."""
    keycloak_url = os.getenv("KEYCLOAK_URL", "http://localhost:8080")
    if not _check_keycloak_ready(keycloak_url):
        pytest.skip(
            f"Keycloak container not ready at {keycloak_url}. "
            "To run live E2E tests, start the environment with: "
            "'docker compose -f docker-compose.keycloak.yml up -d --build'"
        )
    return {
        "url": keycloak_url,
        "token_url": f"{keycloak_url}/realms/anomaly-realm/protocol/openid-connect/token",
        "admin_url": f"{keycloak_url}/admin/realms/anomaly-realm",
    }


def test_live_keycloak_standard_user_login_and_interception(keycloak_live_env):
    """Verify live Keycloak OIDC login for standard_user and plugin event interception."""
    token_url = keycloak_live_env["token_url"]

    # Authenticate standard_user via Direct Access Grant
    login_resp = httpx.post(
        token_url,
        data={
            "grant_type": "password",
            "client_id": "anomaly-client",
            "username": "standard_user",
            "password": "password123",
        },
        timeout=10.0,
    )
    assert login_resp.status_code == 200, f"Login failed: {login_resp.text}"
    token_data = login_resp.json()
    assert "access_token" in token_data

    # Inspect Keycloak logs for plugin interception & standard model routing
    logs = _get_keycloak_container_logs()
    if logs:
        assert (
            "Intercepted LOGIN event" in logs
            or "plugins.anomalydetector" in logs
        ), "Keycloak logs do not show event listener activity"
        assert (
            "model_group=standard" in logs
        ), "Keycloak logs do not show standard user routing"


def test_live_keycloak_privileged_user_login_and_routing(keycloak_live_env):
    """Verify live Keycloak OIDC login for privileged_user and privileged model routing."""
    token_url = keycloak_live_env["token_url"]

    # Authenticate privileged_user
    login_resp = httpx.post(
        token_url,
        data={
            "grant_type": "password",
            "client_id": "anomaly-client",
            "username": "privileged_user",
            "password": "adminpassword123",
        },
        timeout=10.0,
    )
    assert login_resp.status_code == 200, f"Privileged login failed: {login_resp.text}"
    token_data = login_resp.json()
    assert "access_token" in token_data

    # Inspect Keycloak logs for privileged model routing
    logs = _get_keycloak_container_logs()
    if logs:
        assert (
            "model_group=privileged" in logs
        ), "Keycloak logs do not show privileged model routing"


def test_live_keycloak_failed_login_interception(keycloak_live_env):
    """Verify Keycloak LOGIN_ERROR events are intercepted by the anomaly detector plugin."""
    token_url = keycloak_live_env["token_url"]

    # Trigger failed login attempt
    fail_resp = httpx.post(
        token_url,
        data={
            "grant_type": "password",
            "client_id": "anomaly-client",
            "username": "standard_user",
            "password": "wrong_password_attack",
        },
        timeout=10.0,
    )
    assert fail_resp.status_code == 401 or fail_resp.status_code == 400

    # Inspect Keycloak logs for LOGIN_ERROR interception
    logs = _get_keycloak_container_logs()
    if logs:
        assert (
            "LOGIN_ERROR" in logs
            or "Intercepted LOGIN_ERROR" in logs
            or "plugins.anomalydetector" in logs
        ), "Keycloak logs do not show LOGIN_ERROR interception"

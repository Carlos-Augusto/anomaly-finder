"""Global pytest fixtures and test configuration."""

import os
import sys
from typing import Any, Dict
import pytest

# Ensure src/ directory is always discoverable for tests
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))


@pytest.fixture
def sample_standard_session() -> Dict[str, Any]:
    """Sample valid standard user session dictionary."""
    return {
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


@pytest.fixture
def sample_privileged_session() -> Dict[str, Any]:
    """Sample valid privileged user session dictionary."""
    return {
        "hour": 15.0,
        "day_of_week": 3.0,
        "geo_distance": 20.0,
        "session_duration": 3600.0,
        "resource_access_count": 40.0,
        "failed_login_count": 0.0,
        "data_transfer_mb": 80.0,
        "concurrent_sessions": 2.0,
        "action_count": 150.0,
        "is_privileged": True,
    }


@pytest.fixture
def sample_anomalous_session() -> Dict[str, Any]:
    """Sample extreme anomalous session (credential stuffing + impossible travel)."""
    return {
        "hour": 3.0,
        "day_of_week": 6.0,
        "geo_distance": 9000.0,
        "session_duration": 120.0,
        "resource_access_count": 500.0,
        "failed_login_count": 25.0,
        "data_transfer_mb": 15000.0,
        "concurrent_sessions": 8.0,
        "action_count": 800.0,
        "is_privileged": False,
    }

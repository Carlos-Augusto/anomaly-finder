"""Unit tests for REST API Pydantic schemas."""

import pytest
from pydantic import ValidationError

from anomaly_finder.api.schemas import AnomalyResponse, BatchSessionSchema, SessionSchema


def test_session_schema_valid():
    session = SessionSchema(
        hour=12.0,
        day_of_week=3.0,
        geo_distance=25.0,
        session_duration=1200.0,
        resource_access_count=10.0,
        failed_login_count=0.0,
        data_transfer_mb=50.0,
        concurrent_sessions=1.0,
        action_count=30.0,
        is_privileged=False,
    )
    assert session.hour == 12.0
    assert session.is_privileged is False


def test_session_schema_validation_error():
    with pytest.raises(ValidationError):
        # hour out of range (25.0 > 24.0)
        SessionSchema(
            hour=25.0,
            day_of_week=0.0,
            geo_distance=0.0,
            session_duration=10.0,
            resource_access_count=1.0,
            failed_login_count=0.0,
            data_transfer_mb=1.0,
            concurrent_sessions=1.0,
            action_count=1.0,
        )


def test_batch_session_schema():
    batch = BatchSessionSchema(
        sessions=[
            SessionSchema(
                hour=10.0,
                day_of_week=1.0,
                geo_distance=5.0,
                session_duration=300.0,
                resource_access_count=2.0,
                failed_login_count=0.0,
                data_transfer_mb=1.0,
                action_count=5.0,
            )
        ]
    )
    assert len(batch.sessions) == 1

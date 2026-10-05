"""Pydantic schemas for REST API request/response validation."""

from typing import Dict, List
from pydantic import BaseModel, Field


class SessionSchema(BaseModel):
    hour: float = Field(..., ge=0.0, le=24.0, description="Hour of the day (0-23)")
    day_of_week: float = Field(..., ge=0.0, le=6.0, description="Day of week (0=Mon, 6=Sun)")
    geo_distance: float = Field(..., ge=0.0, description="Distance from typical location in km")
    session_duration: float = Field(..., ge=0.0, description="Session length in seconds")
    resource_access_count: float = Field(..., ge=0.0, description="Number of sensitive resources touched")
    failed_login_count: float = Field(..., ge=0.0, description="Pre-session failed logins")
    data_transfer_mb: float = Field(..., ge=0.0, description="Total data transferred in MB")
    concurrent_sessions: float = Field(1.0, ge=0.0, description="Concurrent active sessions")
    action_count: float = Field(..., ge=0.0, description="Total API / IAM actions executed")
    is_privileged: bool = Field(False, description="Whether the user is an admin / privileged account")


class BatchSessionSchema(BaseModel):
    sessions: List[SessionSchema]


class AnomalyResponse(BaseModel):
    is_anomaly: bool
    reconstruction_error: float
    threshold: float
    model_group: str
    top_signal: str
    top_signal_error: float
    feature_attribution: Dict[str, float]

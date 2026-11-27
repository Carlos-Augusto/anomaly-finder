# SPDX-FileCopyrightText: 2026 Carlos Augusto Sanchez Sanchez
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published
# by the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU Affero General Public License for more details.
#
# You should have received a copy of the GNU Affero General Public License
# along with this program. If not, see <https://www.gnu.org/licenses/>.

"""FastAPI REST API for User Session Anomaly Detection."""

import logging
import os

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from anomaly_finder.config import (
    MODEL_PRIVILEGED_ONNX,
    MODEL_PRIVILEGED_PT,
    MODEL_STANDARD_ONNX,
    MODEL_STANDARD_PT,
    SCALER_PRIVILEGED_PKL,
    SCALER_STANDARD_PKL,
    get_default_thresholds,
)
from anomaly_finder.ml.inference import AnomalyDetector

logger = logging.getLogger("anomaly_finder.api")
logging.basicConfig(level=logging.INFO)

LOG_POST_BODY = os.getenv("LOG_POST_BODY", "false").strip().lower() in (
    "true",
    "1",
    "t",
    "yes",
    "y",
)

app = FastAPI(
    title="User Session Anomaly Detection API",
    description="Undercomplete Autoencoder REST Service",
    version="1.0.0",
)


@app.middleware("http")
async def log_post_body(request: Request, call_next):
    if LOG_POST_BODY and request.method == "POST":
        body = await request.body()
        logger.info(
            "Incoming POST %s body: %s", request.url.path, body.decode("utf-8", errors="replace")
        )
    response = await call_next(request)
    return response


# Global detector instance
_detector: AnomalyDetector | None = None


def get_detector() -> AnomalyDetector:
    global _detector
    if _detector is None:
        thresholds = get_default_thresholds()
        use_onnx = os.path.exists(MODEL_STANDARD_ONNX)

        model_std = MODEL_STANDARD_ONNX if use_onnx else MODEL_STANDARD_PT
        model_priv = MODEL_PRIVILEGED_ONNX if use_onnx else MODEL_PRIVILEGED_PT

        _detector = AnomalyDetector(
            model_standard_path=model_std,
            scaler_standard_path=SCALER_STANDARD_PKL,
            threshold_standard=thresholds.get("threshold_standard", 0.5),
            model_privileged_path=model_priv,
            scaler_privileged_path=SCALER_PRIVILEGED_PKL,
            threshold_privileged=thresholds.get("threshold_privileged", 0.5),
            use_onnx=use_onnx,
        )
    return _detector


class SessionSchema(BaseModel):
    hour: float = Field(..., ge=0.0, lt=24.0, description="Hour of the day (0 <= hour < 24)")
    day_of_week: float = Field(..., ge=0.0, le=6.0, description="Day of week (0=Mon, 6=Sun)")
    geo_distance: float = Field(..., ge=0.0, description="Distance from typical location in km")
    session_duration: float = Field(..., ge=0.0, description="Session length in seconds")
    resource_access_count: float = Field(
        ..., ge=0.0, description="Number of sensitive resources touched"
    )
    failed_login_count: float = Field(..., ge=0.0, description="Pre-session failed logins")
    data_transfer_mb: float = Field(..., ge=0.0, description="Total data transferred in MB")
    concurrent_sessions: float = Field(1.0, ge=0.0, description="Concurrent active sessions")
    action_count: float = Field(
        ..., ge=0.0, description="Total API calls or other actions executed"
    )
    is_privileged: bool = Field(
        False, description="Whether the user is an admin / privileged account"
    )


class BatchSessionSchema(BaseModel):
    sessions: list[SessionSchema]


class AnomalyResponse(BaseModel):
    is_anomaly: bool
    reconstruction_error: float
    threshold: float
    model_group: str
    top_signal: str
    top_signal_error: float
    feature_attribution: dict[str, float]


@app.get("/health")
def healthcheck():
    detector = get_detector()
    return {
        "status": "healthy",
        "engine": "ONNX" if detector.use_onnx else "PyTorch",
        "threshold_standard": detector.threshold_standard,
        "threshold_privileged": detector.threshold_privileged,
    }


@app.get("/thresholds")
def read_thresholds():
    return get_default_thresholds()


@app.post("/score", response_model=AnomalyResponse)
def score_single(session: SessionSchema):
    try:
        detector = get_detector()
        result = detector.score_session(session.model_dump())
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/score/batch", response_model=list[AnomalyResponse])
def score_batch(batch: BatchSessionSchema):
    try:
        detector = get_detector()
        results = [detector.score_session(s.model_dump()) for s in batch.sessions]
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

"""FastAPI REST API for IAM Session Anomaly Detection."""

import logging
import os
from typing import List, Optional
from fastapi import FastAPI, HTTPException, Request

from anomaly_finder.api.schemas import AnomalyResponse, BatchSessionSchema, SessionSchema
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

LOG_POST_BODY = os.getenv("LOG_POST_BODY", "false").strip().lower() in ("true", "1", "t", "yes", "y")

app = FastAPI(
    title="IAM Behavioral Anomaly Detection Engine",
    description="Undercomplete Autoencoder REST Service (Decisions 1-9 compliant)",
    version="1.0.0",
)


@app.middleware("http")
async def log_post_body(request: Request, call_next):
    if LOG_POST_BODY and request.method == "POST":
        body = await request.body()
        logger.info("Incoming POST %s body: %s", request.url.path, body.decode("utf-8", errors="replace"))
    response = await call_next(request)
    return response


# Global detector instance
_detector: Optional[AnomalyDetector] = None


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


@app.post("/score/batch", response_model=List[AnomalyResponse])
def score_batch(batch: BatchSessionSchema):
    try:
        detector = get_detector()
        results = [detector.score_session(s.model_dump()) for s in batch.sessions]
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

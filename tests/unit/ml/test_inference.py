"""Unit tests for AnomalyDetector inference and routing."""

import os
import numpy as np
import pytest
import torch

from anomaly_finder.ml.inference import AnomalyDetector
from anomaly_finder.ml.preprocess import generate_synthetic_data
from anomaly_finder.ml.train import run_training_pipeline


@pytest.fixture(scope="module")
def trained_detector(tmp_path_factory):
    tmp_dir = str(tmp_path_factory.mktemp("infer_test"))
    model_std_path = os.path.join(tmp_dir, "model_standard.pt")
    scaler_std_path = os.path.join(tmp_dir, "scaler_standard.pkl")
    model_priv_path = os.path.join(tmp_dir, "model_privileged.pt")
    scaler_priv_path = os.path.join(tmp_dir, "scaler_privileged.pkl")

    model_std, thresh_std, _ = run_training_pipeline(
        is_privileged=False,
        model_dir=tmp_dir,
        epochs=3,
        n_samples=200,
    )
    model_priv, thresh_priv, _ = run_training_pipeline(
        is_privileged=True,
        model_dir=tmp_dir,
        epochs=3,
        n_samples=200,
    )

    detector = AnomalyDetector(
        model_standard_path=model_std_path,
        scaler_standard_path=scaler_std_path,
        threshold_standard=thresh_std,
        model_privileged_path=model_priv_path,
        scaler_privileged_path=scaler_priv_path,
        threshold_privileged=thresh_priv,
        use_onnx=False,
    )
    return detector


def test_detector_standard_session_scoring(trained_detector, sample_standard_session):
    res = trained_detector.score_session(sample_standard_session)
    assert res["model_group"] == "standard"
    assert res["is_privileged"] is False
    assert "reconstruction_error" in res
    assert "threshold" in res
    assert len(res["feature_attribution"]) == 11


def test_detector_privileged_session_scoring(trained_detector, sample_privileged_session):
    res = trained_detector.score_session(sample_privileged_session)
    assert res["model_group"] == "privileged"
    assert res["is_privileged"] is True
    assert "reconstruction_error" in res


def test_detector_anomaly_detection(trained_detector, sample_anomalous_session):
    res = trained_detector.score_session(sample_anomalous_session)
    assert res["is_anomaly"] is True
    assert res["reconstruction_error"] > res["threshold"]
    assert res["top_signal"] in res["feature_attribution"]


def test_detector_batch_scoring(trained_detector):
    df_test = generate_synthetic_data(n_samples=20, is_privileged=False, anomaly_rate=0.2)
    scored = trained_detector.score_batch(df_test)
    assert len(scored) == 20
    assert "is_anomaly_pred" in scored.columns
    assert "reconstruction_error" in scored.columns

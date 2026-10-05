"""Integration test for synthetic generation -> preprocessing -> training -> inference pipeline."""

import os
import pytest

from anomaly_finder.ml.inference import AnomalyDetector
from anomaly_finder.ml.preprocess import generate_synthetic_data, preprocess_features
from anomaly_finder.ml.train import run_training_pipeline


def test_full_ml_lifecycle_pipeline(tmp_path):
    model_dir = str(tmp_path / "models")
    output_dir = str(tmp_path / "outputs")

    # 1. Train standard model
    model_std, thresh_std, _ = run_training_pipeline(
        is_privileged=False,
        model_dir=model_dir,
        output_dir=output_dir,
        epochs=3,
        n_samples=150,
    )

    # 2. Train privileged model
    model_priv, thresh_priv, _ = run_training_pipeline(
        is_privileged=True,
        model_dir=model_dir,
        output_dir=output_dir,
        epochs=3,
        n_samples=150,
    )

    # 3. Instantiate detector
    detector = AnomalyDetector(
        model_standard_path=os.path.join(model_dir, "model_standard.pt"),
        scaler_standard_path=os.path.join(model_dir, "scaler_standard.pkl"),
        threshold_standard=thresh_std,
        model_privileged_path=os.path.join(model_dir, "model_privileged.pt"),
        scaler_privileged_path=os.path.join(model_dir, "scaler_privileged.pkl"),
        threshold_privileged=thresh_priv,
        use_onnx=False,
    )

    # 4. Generate mixed evaluation dataset
    df_eval = generate_synthetic_data(n_samples=40, is_privileged=False, anomaly_rate=0.25)
    scored_df = detector.score_batch(df_eval)

    assert len(scored_df) == 40
    assert "is_anomaly_pred" in scored_df.columns
    assert "reconstruction_error" in scored_df.columns

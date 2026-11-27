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

"""Unit and integration tests for AnomalyDetector inference and explainability."""

import os

import numpy as np
import pytest

from anomaly_finder.ml.inference import AnomalyDetector
from anomaly_finder.ml.preprocess import generate_synthetic_data
from anomaly_finder.ml.train import run_training_pipeline
from scripts.export_onnx import export_model_to_onnx


@pytest.fixture(scope="module")
def setup_models(tmp_path_factory):
    tmp_dir = str(tmp_path_factory.mktemp("models_test"))
    model_std_path = os.path.join(tmp_dir, "model_standard.pt")
    scaler_std_path = os.path.join(tmp_dir, "scaler_standard.pkl")
    model_priv_path = os.path.join(tmp_dir, "model_privileged.pt")
    scaler_priv_path = os.path.join(tmp_dir, "scaler_privileged.pkl")

    # Train standard
    model_std, thresh_std, _ = run_training_pipeline(
        is_privileged=False,
        model_dir=tmp_dir,
        epochs=5,
        n_samples=300,
    )
    # Train privileged
    model_priv, thresh_priv, _ = run_training_pipeline(
        is_privileged=True,
        model_dir=tmp_dir,
        epochs=5,
        n_samples=300,
    )

    # Export ONNX
    onnx_std_path = os.path.join(tmp_dir, "model_standard.onnx")
    onnx_priv_path = os.path.join(tmp_dir, "model_privileged.onnx")
    export_model_to_onnx(model_std_path, onnx_std_path)
    export_model_to_onnx(model_priv_path, onnx_priv_path)

    return {
        "model_std_path": model_std_path,
        "scaler_std_path": scaler_std_path,
        "thresh_std": thresh_std,
        "model_priv_path": model_priv_path,
        "scaler_priv_path": scaler_priv_path,
        "thresh_priv": thresh_priv,
        "onnx_std_path": onnx_std_path,
        "onnx_priv_path": onnx_priv_path,
    }


def test_anomaly_detector_routing_and_scoring(setup_models):
    detector = AnomalyDetector(
        model_standard_path=setup_models["model_std_path"],
        scaler_standard_path=setup_models["scaler_std_path"],
        threshold_standard=setup_models["thresh_std"],
        model_privileged_path=setup_models["model_priv_path"],
        scaler_privileged_path=setup_models["scaler_priv_path"],
        threshold_privileged=setup_models["thresh_priv"],
        use_onnx=False,
    )

    # Standard normal session
    std_normal = {
        "hour": 14.0,
        "day_of_week": 2.0,
        "geo_distance": 10.0,
        "session_duration": 1800.0,
        "resource_access_count": 12.0,
        "failed_login_count": 0.0,
        "data_transfer_mb": 15.0,
        "concurrent_sessions": 1.0,
        "action_count": 45.0,
        "is_privileged": 0,
    }
    res_std = detector.score_session(std_normal)
    assert res_std["model_group"] == "standard"
    assert not res_std["is_privileged"]
    assert "feature_attribution" in res_std
    assert len(res_std["feature_attribution"]) == 11

    # Privileged normal session
    priv_normal = {
        "hour": 15.0,
        "day_of_week": 3.0,
        "geo_distance": 20.0,
        "session_duration": 3600.0,
        "resource_access_count": 40.0,
        "failed_login_count": 0.0,
        "data_transfer_mb": 80.0,
        "concurrent_sessions": 2.0,
        "action_count": 150.0,
        "is_privileged": 1,
    }
    res_priv = detector.score_session(priv_normal)
    assert res_priv["model_group"] == "privileged"
    assert res_priv["is_privileged"]

    # Extreme Anomaly Session (Impossible Travel 8000km & 20GB transfer)
    extreme_anom = {
        "hour": 3.0,
        "day_of_week": 6.0,
        "geo_distance": 8000.0,
        "session_duration": 120.0,
        "resource_access_count": 500.0,
        "failed_login_count": 25.0,
        "data_transfer_mb": 20000.0,
        "concurrent_sessions": 8.0,
        "action_count": 800.0,
        "is_privileged": 0,
    }
    res_anom = detector.score_session(extreme_anom)
    assert res_anom["is_anomaly"] is True
    assert res_anom["reconstruction_error"] > res_anom["threshold"]


def test_batch_scoring(setup_models):
    detector = AnomalyDetector(
        model_standard_path=setup_models["model_std_path"],
        scaler_standard_path=setup_models["scaler_std_path"],
        threshold_standard=setup_models["thresh_std"],
        model_privileged_path=setup_models["model_priv_path"],
        scaler_privileged_path=setup_models["scaler_priv_path"],
        threshold_privileged=setup_models["thresh_priv"],
        use_onnx=False,
    )

    df_test = generate_synthetic_data(n_samples=50, is_privileged=False, anomaly_rate=0.2)
    scored_df = detector.score_batch(df_test)

    assert "is_anomaly_pred" in scored_df.columns
    assert "reconstruction_error" in scored_df.columns
    assert len(scored_df) == 50


def test_onnx_runtime_inference_parity(setup_models):
    detector_pt = AnomalyDetector(
        model_standard_path=setup_models["model_std_path"],
        scaler_standard_path=setup_models["scaler_std_path"],
        threshold_standard=setup_models["thresh_std"],
        model_privileged_path=setup_models["model_priv_path"],
        scaler_privileged_path=setup_models["scaler_priv_path"],
        threshold_privileged=setup_models["thresh_priv"],
        use_onnx=False,
    )

    detector_onnx = AnomalyDetector(
        model_standard_path=setup_models["onnx_std_path"],
        scaler_standard_path=setup_models["scaler_std_path"],
        threshold_standard=setup_models["thresh_std"],
        model_privileged_path=setup_models["onnx_priv_path"],
        scaler_privileged_path=setup_models["scaler_priv_path"],
        threshold_privileged=setup_models["thresh_priv"],
        use_onnx=True,
    )

    session = {
        "hour": 12.0,
        "day_of_week": 1.0,
        "geo_distance": 50.0,
        "session_duration": 2000.0,
        "resource_access_count": 15.0,
        "failed_login_count": 1.0,
        "data_transfer_mb": 30.0,
        "concurrent_sessions": 1.0,
        "action_count": 60.0,
        "is_privileged": 0,
    }

    res_pt = detector_pt.score_session(session)
    res_onnx = detector_onnx.score_session(session)

    np.testing.assert_allclose(
        res_pt["reconstruction_error"],
        res_onnx["reconstruction_error"],
        rtol=1e-4,
        atol=1e-5,
    )
    assert res_pt["is_anomaly"] == res_onnx["is_anomaly"]
    assert res_pt["top_signal"] == res_onnx["top_signal"]

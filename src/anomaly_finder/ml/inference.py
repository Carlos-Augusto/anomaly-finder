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

"""Inference Engine, Routing, and Per-Feature Anomaly Attribution."""

import os
from typing import Any

import numpy as np
import pandas as pd
import torch

from anomaly_finder.ml.model import Autoencoder
from anomaly_finder.ml.preprocess import (
    ENGINEERED_FEATURE_NAMES,
    load_scaler,
    preprocess_single_session,
)


class AnomalyDetector:
    """Multi-model Inference Engine for Unsupervised User Session Anomaly Detection.

    Supports:
    - Model segregation for Standard vs Privileged users.
    - Dynamic 99th percentile threshold checks.
    - Per-feature error attribution for explainability.
    - Native PyTorch or ONNX Runtime execution.
    """

    def __init__(
        self,
        model_standard_path: str = "models/model_standard.pt",
        scaler_standard_path: str = "models/scaler_standard.pkl",
        threshold_standard: float = 0.5,
        model_privileged_path: str | None = None,
        scaler_privileged_path: str | None = None,
        threshold_privileged: float = 0.5,
        use_onnx: bool = False,
    ):
        self.use_onnx = use_onnx
        self.threshold_standard = threshold_standard
        self.threshold_privileged = threshold_privileged

        # Fallback paths for privileged model if not provided
        if model_privileged_path is None:
            model_privileged_path = (
                "models/model_privileged.onnx" if use_onnx else "models/model_privileged.pt"
            )
        if scaler_privileged_path is None:
            scaler_privileged_path = "models/scaler_privileged.pkl"

        # Load Scalers
        self.scaler_standard = (
            load_scaler(scaler_standard_path) if os.path.exists(scaler_standard_path) else None
        )
        self.scaler_privileged = (
            load_scaler(scaler_privileged_path)
            if (scaler_privileged_path and os.path.exists(scaler_privileged_path))
            else self.scaler_standard
        )

        # Load Models (PyTorch or ONNX)
        if use_onnx:
            import onnxruntime as ort

            self.session_standard = (
                ort.InferenceSession(model_standard_path)
                if (model_standard_path and os.path.exists(model_standard_path))
                else None
            )
            self.session_privileged = (
                ort.InferenceSession(model_privileged_path)
                if (
                    model_privileged_path
                    and os.path.exists(model_privileged_path)
                    and model_privileged_path != model_standard_path
                )
                else self.session_standard
            )
        else:
            self.model_standard = Autoencoder(input_dim=11, latent_dim=6)
            if os.path.exists(model_standard_path):
                self.model_standard.load_state_dict(
                    torch.load(model_standard_path, map_location=torch.device("cpu"))
                )
            self.model_standard.eval()

            if (
                model_privileged_path
                and os.path.exists(model_privileged_path)
                and model_privileged_path != model_standard_path
            ):
                self.model_privileged = Autoencoder(input_dim=11, latent_dim=6)
                self.model_privileged.load_state_dict(
                    torch.load(model_privileged_path, map_location=torch.device("cpu"))
                )
                self.model_privileged.eval()
            else:
                self.model_privileged = self.model_standard

    def _predict_raw(self, scaled_inputs: np.ndarray, is_privileged: bool = False) -> np.ndarray:
        """Runs model inference to reconstruct inputs."""
        if self.use_onnx:
            session = self.session_privileged if is_privileged else self.session_standard
            if session is None:
                raise RuntimeError("ONNX session not initialized.")
            input_name = session.get_inputs()[0].name
            reconstructions = session.run(None, {input_name: scaled_inputs.astype(np.float32)})[0]
            return reconstructions
        else:
            model = self.model_privileged if is_privileged else self.model_standard
            with torch.no_grad():
                tensor_in = torch.tensor(scaled_inputs, dtype=torch.float32)
                reconstructions = model(tensor_in).cpu().numpy()
            return reconstructions

    def score_session(
        self,
        session_data: dict[str, Any],
    ) -> dict[str, Any]:
        """Scores a single user session dictionary and returns anomaly verdict with explainability.

        Decision 6: Segregates based on `is_privileged`.
        Decision 7: Compares MSE against 99th percentile threshold and decomposes per-feature error.
        """
        is_privileged = bool(session_data.get("is_privileged", 0))
        scaler = self.scaler_privileged if is_privileged else self.scaler_standard
        threshold = self.threshold_privileged if is_privileged else self.threshold_standard

        if scaler is None:
            raise RuntimeError("Preprocessing scaler is not loaded.")

        # Preprocess single session -> (1, 11)
        scaled_features = preprocess_single_session(session_data, scaler)

        # Run forward pass reconstruction
        reconstruction = self._predict_raw(scaled_features, is_privileged=is_privileged)

        # Compute per-feature squared error
        feature_diff = scaled_features[0] - reconstruction[0]
        per_feature_sq_err = np.square(feature_diff)
        total_error = float(np.mean(per_feature_sq_err))

        # Explainability & Attribution
        attributions: dict[str, float] = {}
        for name, err in zip(ENGINEERED_FEATURE_NAMES, per_feature_sq_err):
            attributions[name] = float(err)

        # Sort feature attributions descending
        sorted_attributions = dict(
            sorted(attributions.items(), key=lambda item: item[1], reverse=True)
        )

        is_anomaly = bool(total_error > threshold)
        top_contributor = list(sorted_attributions.keys())[0]

        return {
            "is_anomaly": is_anomaly,
            "reconstruction_error": total_error,
            "threshold": threshold,
            "is_privileged": is_privileged,
            "model_group": "privileged" if is_privileged else "standard",
            "top_signal": top_contributor,
            "top_signal_error": sorted_attributions[top_contributor],
            "feature_attribution": sorted_attributions,
        }

    def score_batch(
        self,
        df: pd.DataFrame,
    ) -> pd.DataFrame:
        """Scores a batch dataframe of sessions with group routing."""
        results = []
        for _, row in df.iterrows():
            session_dict = row.to_dict()
            score_res = self.score_session(session_dict)
            results.append(
                {
                    "is_anomaly_pred": score_res["is_anomaly"],
                    "reconstruction_error": score_res["reconstruction_error"],
                    "threshold": score_res["threshold"],
                    "top_signal": score_res["top_signal"],
                }
            )

        df_out = df.copy()
        res_df = pd.DataFrame(results, index=df.index)
        for col in res_df.columns:
            df_out[col] = res_df[col]
        return df_out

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

"""Main Training Script for Unsupervised User Session Anomaly Detection."""

import os

import numpy as np
import pandas as pd

from anomaly_finder.config import save_thresholds
from anomaly_finder.ml.inference import AnomalyDetector
from anomaly_finder.ml.preprocess import generate_synthetic_data
from anomaly_finder.ml.train import plot_loss_curves, run_training_pipeline
from scripts.export_onnx import export_model_to_onnx


def main():
    print("================================================================")
    print("  USER SESSION ANOMALY DETECTION - ORCHESTRATION PIPELINE  ")
    print("================================================================")

    os.makedirs("models", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)

    # 1. Train Standard User Model (Model A)
    print("\n--- [1/5] Training Standard User Autoencoder ---")
    model_std, thresh_std, hist_std = run_training_pipeline(
        is_privileged=False,
        model_dir="models",
        output_dir="outputs",
        epochs=40,
        n_samples=6000,
    )

    # 2. Train Privileged User Model (Model B)
    print("\n--- [2/5] Training Privileged User Autoencoder ---")
    model_priv, thresh_priv, hist_priv = run_training_pipeline(
        is_privileged=True,
        model_dir="models",
        output_dir="outputs",
        epochs=40,
        n_samples=5000,
    )

    # Save dynamic thresholds
    save_thresholds(thresh_std, thresh_priv)

    # 3. Export Loss Curves & Threshold Report
    print("\n--- [3/5] Generating Loss Curves and Calibration Report ---")
    plot_loss_curves(hist_std, hist_priv, save_path="outputs/loss_curves.png")

    report_content = f"""User Session Anomaly Detection - Calibration Report
======================================================
Architecture: 11 -> 32 -> 16 -> 6 -> 16 -> 32 -> 11
Output Activation: Linear (Identity)
Bottleneck Neurons: 6

Calibrated Thresholds (99th Percentile Normal Val Set):
- Standard User Model Threshold   : {thresh_std:.6f}
- Privileged User Model Threshold : {thresh_priv:.6f}

Artifacts:
- Standard Model: models/model_standard.pt, models/scaler_standard.pkl
- Privileged Model: models/model_privileged.pt, models/scaler_privileged.pkl
- Loss Curves: outputs/loss_curves.png
"""
    with open("outputs/threshold_report.txt", "w") as f:
        f.write(report_content)
    print("[+] Generated outputs/loss_curves.png and outputs/threshold_report.txt")

    # 4. Export ONNX Models for JVM Deployment
    print("\n--- [4/5] Exporting Models to ONNX Format ---")
    export_model_to_onnx("models/model_standard.pt", "models/model_standard.onnx")
    export_model_to_onnx("models/model_privileged.pt", "models/model_privileged.onnx")

    # 5. Evaluate on Mixed Test Dataset and Log Anomalies
    print("\n--- [5/5] Evaluating Multi-Model Inference Engine ---")
    detector = AnomalyDetector(
        model_standard_path="models/model_standard.pt",
        scaler_standard_path="models/scaler_standard.pkl",
        threshold_standard=thresh_std,
        model_privileged_path="models/model_privileged.pt",
        scaler_privileged_path="models/scaler_privileged.pkl",
        threshold_privileged=thresh_priv,
        use_onnx=False,
    )

    # Generate mixed evaluation dataset
    df_test_std = generate_synthetic_data(
        n_samples=500, is_privileged=False, anomaly_rate=0.10, seed=999
    )
    df_test_priv = generate_synthetic_data(
        n_samples=500, is_privileged=True, anomaly_rate=0.10, seed=888
    )
    df_test_all = pd.concat([df_test_std, df_test_priv], ignore_index=True)

    scored_df = detector.score_batch(df_test_all)

    # Check metrics
    y_true = scored_df["is_anomaly"].values
    y_pred = scored_df["is_anomaly_pred"].values

    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    print("\nEvaluation Results on Test Set (1000 sessions, 10% anomalies):")
    print(f"  - Precision : {precision * 100:.2f}%")
    print(f"  - Recall    : {recall * 100:.2f}%")
    print(f"  - F1-Score  : {f1 * 100:.2f}%")
    print(
        f"  - Normal FP rate: {fp / (tn + fp) * 100:.2f}% (99th percentile threshold targets ~1%)"
    )

    # Save anomalies log
    anomalies_df = scored_df[scored_df["is_anomaly_pred"] == True]
    anomalies_df.to_csv("outputs/anomalies_log.csv", index=False)
    print(
        f"[+] Saved detected anomalies log to outputs/anomalies_log.csv ({len(anomalies_df)} alerts)"
    )

    print("\n[✓] Pipeline execution finished successfully.")


if __name__ == "__main__":
    main()

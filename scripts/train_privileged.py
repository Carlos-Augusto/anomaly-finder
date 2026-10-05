"""Dedicated Training Script for Privileged Admin Autoencoder (Decision 6)."""

import os
from anomaly_finder.config import get_default_thresholds, save_thresholds
from anomaly_finder.ml.train import run_training_pipeline


def main():
    print("[*] Starting dedicated training for Privileged IAM User model...")
    model, threshold_priv, history = run_training_pipeline(
        is_privileged=True,
        model_dir="models",
        output_dir="outputs",
        epochs=40,
        n_samples=5000,
    )

    # Update threshold config
    current_thresholds = get_default_thresholds()
    save_thresholds(
        standard_thresh=current_thresholds.get("threshold_standard", 0.5),
        privileged_thresh=threshold_priv,
    )
    print(f"[✓] Privileged model training complete. Threshold: {threshold_priv:.5f}")


if __name__ == "__main__":
    main()

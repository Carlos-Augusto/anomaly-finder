"""Machine learning models, preprocessing, training, and inference."""

from anomaly_finder.ml.model import Autoencoder, AnomalyAutoencoder
from anomaly_finder.ml.preprocess import (
    preprocess_features,
    preprocess_single_session,
    generate_synthetic_data,
    engineer_features,
    save_scaler,
    load_scaler,
    RAW_FEATURE_NAMES,
    ENGINEERED_FEATURE_NAMES,
)
from anomaly_finder.ml.train import (
    train_autoencoder,
    compute_reconstruction_errors,
    calculate_threshold,
    plot_loss_curves,
    run_training_pipeline,
)
from anomaly_finder.ml.inference import AnomalyDetector

__all__ = [
    "Autoencoder",
    "AnomalyAutoencoder",
    "preprocess_features",
    "preprocess_single_session",
    "generate_synthetic_data",
    "engineer_features",
    "save_scaler",
    "load_scaler",
    "train_autoencoder",
    "compute_reconstruction_errors",
    "calculate_threshold",
    "plot_loss_curves",
    "run_training_pipeline",
    "AnomalyDetector",
    "RAW_FEATURE_NAMES",
    "ENGINEERED_FEATURE_NAMES",
]

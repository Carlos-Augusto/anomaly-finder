"""Unit tests for ML training loops, error computation, and threshold calculations."""

import os
import numpy as np
import pytest
import torch

from anomaly_finder.ml.model import Autoencoder
from anomaly_finder.ml.train import (
    calculate_threshold,
    compute_reconstruction_errors,
    plot_loss_curves,
    train_autoencoder,
)


def test_compute_reconstruction_errors():
    model = Autoencoder(input_dim=11, latent_dim=6)
    x = torch.randn(20, 11)

    sample_errors, per_feature_errors = compute_reconstruction_errors(model, x)

    assert sample_errors.shape == (20,)
    assert per_feature_errors.shape == (20, 11)
    assert (sample_errors >= 0).all()
    assert (per_feature_errors >= 0).all()


def test_calculate_threshold():
    errors = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    thresh = calculate_threshold(errors, percentile=90.0)
    assert thresh == pytest.approx(0.91, rel=1e-1)


def test_train_autoencoder_fast():
    np.random.seed(42)
    train_data = np.random.randn(100, 11).astype(np.float32)
    val_data = np.random.randn(25, 11).astype(np.float32)

    model, history, thresh = train_autoencoder(
        train_data=train_data,
        val_data=val_data,
        epochs=3,
        batch_size=32,
    )

    assert isinstance(model, Autoencoder)
    assert len(history["train_loss"]) == 3
    assert len(history["val_loss"]) == 3
    assert thresh > 0.0


def test_plot_loss_curves(tmp_path):
    history = {"train_loss": [0.5, 0.3, 0.2], "val_loss": [0.6, 0.4, 0.3]}
    output_path = str(tmp_path / "loss.png")
    plot_loss_curves(history, save_path=output_path)
    assert os.path.exists(output_path)

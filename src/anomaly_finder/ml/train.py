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

"""Training Pipeline and Dynamic Threshold Calibration."""

import os

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from anomaly_finder.ml.model import Autoencoder
from anomaly_finder.ml.preprocess import (
    generate_synthetic_data,
    preprocess_features,
    save_scaler,
)


def compute_reconstruction_errors(
    model: Autoencoder,
    data_tensor: torch.Tensor,
    device: torch.device = torch.device("cpu"),
) -> tuple[np.ndarray, np.ndarray]:
    """Computes sample MSE loss and per-feature squared reconstruction errors.

    Returns:
    - sample_errors: 1D array of mean squared errors for each sample
    - per_feature_errors: 2D array of squared errors of shape (N, 11)
    """
    model.eval()
    with torch.no_grad():
        inputs = data_tensor.to(device)
        reconstructions = model(inputs)
        diff = (inputs - reconstructions).cpu().numpy()
        per_feature_errors = np.square(diff)
        sample_errors = np.mean(per_feature_errors, axis=1)

    return sample_errors, per_feature_errors


def calculate_threshold(
    val_errors: np.ndarray,
    percentile: float = 99.0,
) -> float:
    """Calculates dynamic anomaly threshold using the specified percentile of normal validation errors."""
    return float(np.percentile(val_errors, percentile))


def train_autoencoder(
    train_data: np.ndarray,
    val_data: np.ndarray,
    epochs: int = 40,
    batch_size: int = 64,
    learning_rate: float = 0.001,
    weight_decay: float = 1e-5,
    device: torch.device | None = None,
    seed: int = 42,
) -> tuple[Autoencoder, dict[str, list[float]], float]:
    """Trains the autoencoder model using a manual PyTorch training loop."""
    if device is None:
        device = torch.device("cpu")

    torch.manual_seed(seed)
    np.random.seed(seed)

    input_dim = train_data.shape[1]
    model = Autoencoder(input_dim=input_dim, latent_dim=6).to(device)

    train_tensor = torch.tensor(train_data, dtype=torch.float32)
    val_tensor = torch.tensor(val_data, dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(train_tensor, train_tensor),
        batch_size=batch_size,
        shuffle=True,
    )

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
    )

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for batch_x, _ in train_loader:
            batch_x = batch_x.to(device)
            optimizer.zero_grad()
            outputs = model(batch_x)
            loss = criterion(outputs, batch_x)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * batch_x.size(0)

        train_loss = running_loss / len(train_tensor)

        # Validation Loss
        model.eval()
        with torch.no_grad():
            val_out = model(val_tensor.to(device))
            val_loss = criterion(val_out, val_tensor.to(device)).item()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

    # Compute dynamic threshold on normal validation set (99th percentile)
    val_sample_errors, _ = compute_reconstruction_errors(model, val_tensor, device=device)
    threshold = calculate_threshold(val_sample_errors, percentile=99.0)

    return model, history, threshold


def plot_loss_curves(
    standard_history: dict[str, list[float]],
    privileged_history: dict[str, list[float]] | None = None,
    save_path: str = "outputs/loss_curves.png",
) -> None:
    """Plots and saves training and validation loss curves."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig, axes = plt.subplots(1, 2 if privileged_history else 1, figsize=(12, 5))

    if privileged_history:
        ax_std, ax_priv = axes
    else:
        ax_std = axes

    # Standard model plot
    ax_std.plot(standard_history["train_loss"], label="Train Loss", color="tab:blue")
    ax_std.plot(standard_history["val_loss"], label="Val Loss", color="tab:orange", linestyle="--")
    ax_std.set_title("Standard User Model Loss Curve")
    ax_std.set_xlabel("Epoch")
    ax_std.set_ylabel("MSE Loss")
    ax_std.grid(True, alpha=0.3)
    ax_std.legend()

    if privileged_history:
        ax_priv.plot(privileged_history["train_loss"], label="Train Loss", color="tab:green")
        ax_priv.plot(
            privileged_history["val_loss"], label="Val Loss", color="tab:red", linestyle="--"
        )
        ax_priv.set_title("Privileged User Model Loss Curve")
        ax_priv.set_xlabel("Epoch")
        ax_priv.set_ylabel("MSE Loss")
        ax_priv.grid(True, alpha=0.3)
        ax_priv.legend()

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def run_training_pipeline(
    is_privileged: bool = False,
    model_dir: str = "models",
    output_dir: str = "outputs",
    epochs: int = 40,
    n_samples: int = 6000,
) -> tuple[Autoencoder, float, dict[str, list[float]]]:
    """Runs the workflow to generate data, train model, save scaler and model weights."""
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    group_name = "privileged" if is_privileged else "standard"
    print(f"[*] Training {group_name.capitalize()} User Anomaly Autoencoder...")

    # Generate 100% normal data for unsupervised training and validation
    df_train_raw = generate_synthetic_data(
        n_samples=n_samples, is_privileged=is_privileged, anomaly_rate=0.0, seed=42
    )
    df_val_raw = generate_synthetic_data(
        n_samples=int(n_samples * 0.25), is_privileged=is_privileged, anomaly_rate=0.0, seed=101
    )

    # Preprocess & scale
    train_scaled, scaler = preprocess_features(df_train_raw, fit_scaler=True)
    val_scaled, _ = preprocess_features(df_val_raw, scaler=scaler, fit_scaler=False)

    # Train model
    model, history, threshold = train_autoencoder(
        train_data=train_scaled,
        val_data=val_scaled,
        epochs=epochs,
        batch_size=64,
        learning_rate=0.001,
    )

    # Save artifacts
    model_path = os.path.join(model_dir, f"model_{group_name}.pt")
    scaler_path = os.path.join(model_dir, f"scaler_{group_name}.pkl")

    torch.save(model.state_dict(), model_path)
    save_scaler(scaler, scaler_path)

    print(f"[+] Saved {group_name} model to {model_path}")
    print(f"[+] Saved {group_name} scaler to {scaler_path}")
    print(f"[+] Dynamic 99th percentile threshold for {group_name}: {threshold:.5f}")

    return model, threshold, history

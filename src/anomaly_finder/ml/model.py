"""PyTorch Autoencoder Architecture for IAM Behavioral Anomaly Detection."""

import torch
import torch.nn as nn


class Autoencoder(nn.Module):
    """Undercomplete feedforward autoencoder with symmetric 32->16->6->16->32 architecture.

    Features:
    - Input Layer: 11 engineered features
    - Dense Layer 1: 32 units with ReLU, Batch Normalization, and 15% Dropout
    - Dense Layer 2: 16 units with ReLU
    - Latent Bottleneck: 6 units (compressed representation)
    - Dense Layer 3: 16 units with ReLU
    - Dense Layer 4: 32 units with ReLU
    - Output Layer: 11 units with Linear activation (unbounded for extreme error sensitivity)
    """

    def __init__(self, input_dim: int = 11, latent_dim: int = 6, dropout_rate: float = 0.15):
        super(Autoencoder, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder Network
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Dropout(dropout_rate),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, latent_dim),
            nn.ReLU(),
        )

        # Decoder Network
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, input_dim),
            # Linear activation on output (Identity)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Compresses input into the latent space fingerprint."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstructs features from latent space fingerprint."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full autoencoder forward pass."""
        latent = self.encode(x)
        reconstruction = self.decode(latent)
        return reconstruction


# Alias for backwards compatibility
AnomalyAutoencoder = Autoencoder

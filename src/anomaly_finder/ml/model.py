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

"""PyTorch Autoencoder Architecture for User Session Anomaly Detection."""

import torch
from torch import nn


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
        super().__init__()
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
        """Compresses input into the latent space."""
        return self.encoder(x)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Reconstructs features from the latent space."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Full autoencoder forward pass."""
        latent = self.encode(x)
        reconstruction = self.decode(latent)
        return reconstruction


# Alias for backwards compatibility
AnomalyAutoencoder = Autoencoder

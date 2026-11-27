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

"""Unit tests for PyTorch Autoencoder architecture."""

import torch
from torch import nn

from anomaly_finder.ml.model import Autoencoder


def test_autoencoder_layer_dimensions_and_structure():
    model = Autoencoder(input_dim=11, latent_dim=6, dropout_rate=0.15)

    # Check encoder layers
    assert isinstance(model.encoder[0], nn.Linear)
    assert model.encoder[0].in_features == 11
    assert model.encoder[0].out_features == 32

    assert isinstance(model.encoder[1], nn.ReLU)
    assert isinstance(model.encoder[2], nn.BatchNorm1d)
    assert isinstance(model.encoder[3], nn.Dropout)
    assert model.encoder[3].p == 0.15

    assert isinstance(model.encoder[4], nn.Linear)
    assert model.encoder[4].in_features == 32
    assert model.encoder[4].out_features == 16

    assert isinstance(model.encoder[6], nn.Linear)
    assert model.encoder[6].in_features == 16
    assert model.encoder[6].out_features == 6

    # Check decoder layers
    assert isinstance(model.decoder[0], nn.Linear)
    assert model.decoder[0].in_features == 6
    assert model.decoder[0].out_features == 16

    assert isinstance(model.decoder[2], nn.Linear)
    assert model.decoder[2].in_features == 16
    assert model.decoder[2].out_features == 32

    assert isinstance(model.decoder[4], nn.Linear)
    assert model.decoder[4].in_features == 32
    assert model.decoder[4].out_features == 11


def test_autoencoder_forward_and_latent_shapes():
    model = Autoencoder(input_dim=11, latent_dim=6)
    model.eval()

    batch_size = 16
    x = torch.randn(batch_size, 11)

    with torch.no_grad():
        latent = model.encode(x)
        reconstruction = model(x)

    assert latent.shape == (batch_size, 6)
    assert reconstruction.shape == (batch_size, 11)


def test_linear_unbounded_output():
    """Decision 4: Output activation is linear (identity) so reconstruction is unbounded."""
    model = Autoencoder(input_dim=11, latent_dim=6)
    model.eval()

    x = torch.randn(32, 11) * 5.0
    with torch.no_grad():
        out = model(x)

    # Outputs should not be strictly bounded between [0, 1] as sigmoid would enforce
    assert (out.min() < 0.0) or (out.max() > 1.0)

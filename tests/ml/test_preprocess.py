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

"""Unit tests for feature engineering, preprocessing, and synthetic data generation."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from anomaly_finder.ml.preprocess import (
    ENGINEERED_FEATURE_NAMES,
    engineer_features,
    generate_synthetic_data,
    preprocess_features,
    preprocess_single_session,
)


def test_engineer_features_dimensions_and_columns():
    df_raw = pd.DataFrame(
        {
            "hour": [0, 6, 12, 18, 23],
            "day_of_week": [0, 1, 3, 5, 6],
            "geo_distance": [0.0, 10.0, 100.0, 500.0, 1000.0],
            "session_duration": [120, 600, 1800, 3600, 7200],
            "resource_access_count": [1, 5, 12, 20, 50],
            "failed_login_count": [0, 1, 0, 2, 5],
            "data_transfer_mb": [1.5, 10.0, 50.0, 200.0, 1000.0],
            "concurrent_sessions": [1, 1, 2, 2, 3],
            "action_count": [5, 20, 50, 100, 300],
        }
    )

    df_eng = engineer_features(df_raw)

    assert df_eng.shape == (5, 11)
    assert list(df_eng.columns) == ENGINEERED_FEATURE_NAMES

    # Test cyclic bounds
    assert df_eng["sin_hour"].between(-1.0, 1.0).all()
    assert df_eng["cos_hour"].between(-1.0, 1.0).all()
    assert df_eng["sin_day"].between(-1.0, 1.0).all()
    assert df_eng["cos_day"].between(-1.0, 1.0).all()

    # Test hour 0 cyclic values
    np.testing.assert_allclose(df_eng.loc[0, "sin_hour"], 0.0, atol=1e-6)
    np.testing.assert_allclose(df_eng.loc[0, "cos_hour"], 1.0, atol=1e-6)

    # Test log1p transform
    expected_log_dist = np.log1p([0.0, 10.0, 100.0, 500.0, 1000.0])
    np.testing.assert_allclose(df_eng["log_geo_distance"].values, expected_log_dist, rtol=1e-5)


def test_preprocess_features_scaler():
    df_raw = generate_synthetic_data(n_samples=200, is_privileged=False, anomaly_rate=0.0)
    scaled_train, scaler = preprocess_features(df_raw, fit_scaler=True)

    assert isinstance(scaler, StandardScaler)
    assert scaled_train.shape == (200, 11)
    assert scaled_train.dtype == np.float32

    # Scaled training data should have mean ~0 and std ~1
    np.testing.assert_allclose(scaled_train.mean(axis=0), 0.0, atol=1e-1)
    np.testing.assert_allclose(scaled_train.std(axis=0), 1.0, atol=1e-1)


def test_preprocess_single_session():
    df_raw = generate_synthetic_data(n_samples=100, is_privileged=False, anomaly_rate=0.0)
    _, scaler = preprocess_features(df_raw, fit_scaler=True)

    session = {
        "hour": 14,
        "day_of_week": 2,
        "geo_distance": 20.0,
        "session_duration": 1800,
        "resource_access_count": 10,
        "failed_login_count": 0,
        "data_transfer_mb": 15.0,
        "concurrent_sessions": 1,
        "action_count": 40,
    }

    scaled = preprocess_single_session(session, scaler)
    assert scaled.shape == (1, 11)
    assert scaled.dtype == np.float32


def test_synthetic_data_generation():
    df_std = generate_synthetic_data(n_samples=500, is_privileged=False, anomaly_rate=0.1)
    df_priv = generate_synthetic_data(n_samples=500, is_privileged=True, anomaly_rate=0.1)

    assert len(df_std) == 500
    assert len(df_priv) == 500

    assert (df_std["is_privileged"] == 0).all()
    assert (df_priv["is_privileged"] == 1).all()

    # Check anomaly counts
    assert df_std["is_anomaly"].sum() == 50
    assert df_priv["is_anomaly"].sum() == 50

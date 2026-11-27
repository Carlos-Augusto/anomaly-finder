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

"""Feature Preprocessing, Engineering, and Synthetic Data Generation for User Sessions."""

import pickle

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Raw feature names before transformation (plus routing flag is_privileged)
RAW_FEATURE_NAMES: list[str] = [
    "hour",
    "day_of_week",
    "geo_distance",
    "session_duration",
    "resource_access_count",
    "failed_login_count",
    "data_transfer_mb",
    "concurrent_sessions",
    "action_count",
]

# Engineered feature names (11 dimensions)
ENGINEERED_FEATURE_NAMES: list[str] = [
    "sin_hour",
    "cos_hour",
    "sin_day",
    "cos_day",
    "log_geo_distance",
    "session_duration",
    "resource_access_count",
    "failed_login_count",
    "data_transfer_mb",
    "concurrent_sessions",
    "action_count",
]


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Applies cyclic encoding on Hour/Day and log1p on Geolocation Distance.

    Converts raw 7 continuous + 2 time features into 11 engineered features:
    - hour (0 <= hour < 24) -> sin_hour, cos_hour
    - day_of_week (0-6) -> sin_day, cos_day
    - geo_distance -> log(1 + geo_distance)
    - 6 raw behavioral columns preserved
    """
    df_out = pd.DataFrame(index=df.index)

    # 1. Cyclic encoding for Hour (period = 24)
    hour = df["hour"].astype(float)
    df_out["sin_hour"] = np.sin(2.0 * np.pi * hour / 24.0)
    df_out["cos_hour"] = np.cos(2.0 * np.pi * hour / 24.0)

    # 2. Cyclic encoding for Day of Week (period = 7)
    day = df["day_of_week"].astype(float)
    df_out["sin_day"] = np.sin(2.0 * np.pi * day / 7.0)
    df_out["cos_day"] = np.cos(2.0 * np.pi * day / 7.0)

    # 3. Log-transform for Geolocation Distance
    geo_dist = np.maximum(0.0, df["geo_distance"].astype(float))
    df_out["log_geo_distance"] = np.log1p(geo_dist)

    # 4. Numerical behavioral metrics
    for col in [
        "session_duration",
        "resource_access_count",
        "failed_login_count",
        "data_transfer_mb",
        "concurrent_sessions",
        "action_count",
    ]:
        if col in df.columns:
            df_out[col] = df[col].astype(float)
        else:
            df_out[col] = 0.0

    return df_out[ENGINEERED_FEATURE_NAMES]


def preprocess_features(
    df: pd.DataFrame,
    scaler: StandardScaler | None = None,
    fit_scaler: bool = False,
) -> tuple[np.ndarray, StandardScaler]:
    """Engineers features and normalizes them using StandardScaler."""
    df_engineered = engineer_features(df)

    if fit_scaler or scaler is None:
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(df_engineered)
    else:
        scaled_features = scaler.transform(df_engineered)

    return scaled_features.astype(np.float32), scaler


def preprocess_single_session(
    session: dict[str, float | int],
    scaler: StandardScaler,
) -> np.ndarray:
    """Preprocesses a single session dictionary for inference.

    Returns a 2D float32 numpy array of shape (1, 11).
    """
    df = pd.DataFrame([session])
    scaled, _ = preprocess_features(df, scaler=scaler, fit_scaler=False)
    return scaled


def save_scaler(scaler: StandardScaler, filepath: str) -> None:
    """Persists fitted StandardScaler to disk."""
    with open(filepath, "wb") as f:
        pickle.dump(scaler, f)


def load_scaler(filepath: str) -> StandardScaler:
    """Loads fitted StandardScaler from disk."""
    with open(filepath, "rb") as f:
        return pickle.load(f)


def generate_synthetic_data(
    n_samples: int = 5000,
    is_privileged: bool = False,
    anomaly_rate: float = 0.05,
    seed: int = 42,
) -> pd.DataFrame:
    """Generates synthetic user session logs for training and evaluation.

    Simulates normal vs anomalous behavior tailored to user privilege group:
    - Standard Users: Business hours (8-18), low geo distance (0-50km), moderate resources, 0-1 failed logins.
    - Privileged Users: Extended hours, higher resources, elevated data transfer.
    - Anomalies: Extreme geo travel (impossible velocity), midnight activity, large data exfiltration, many failed logins.
    """
    rng = np.random.default_rng(seed)

    n_anomalies = int(n_samples * anomaly_rate)
    n_normal = n_samples - n_anomalies

    # 1. Generate Normal Sessions
    if not is_privileged:
        # Standard user normal distribution
        hour_norm = rng.normal(loc=13.0, scale=3.0, size=n_normal) % 24
        day_norm = rng.choice(
            [0, 1, 2, 3, 4], size=n_normal, p=[0.2, 0.2, 0.2, 0.2, 0.2]
        )  # Mon-Fri
        geo_norm = rng.exponential(scale=15.0, size=n_normal)  # mostly local < 50km
        duration_norm = rng.normal(loc=1800.0, scale=600.0, size=n_normal).clip(min=60)
        resources_norm = rng.poisson(lam=12, size=n_normal)
        failed_logins_norm = rng.choice([0, 1], size=n_normal, p=[0.95, 0.05])
        transfer_norm = rng.lognormal(mean=2.0, sigma=0.5, size=n_normal)  # ~7-15 MB
        concurrent_norm = rng.choice([1, 2], size=n_normal, p=[0.9, 0.1])
        actions_norm = rng.poisson(lam=45, size=n_normal)
    else:
        # Privileged admin normal distribution
        hour_norm = rng.normal(loc=14.0, scale=4.5, size=n_normal) % 24
        day_norm = rng.choice([0, 1, 2, 3, 4, 5, 6], size=n_normal)
        geo_norm = rng.exponential(scale=25.0, size=n_normal)
        duration_norm = rng.normal(loc=3600.0, scale=1200.0, size=n_normal).clip(min=120)
        resources_norm = rng.poisson(lam=40, size=n_normal)  # higher privilege scope
        failed_logins_norm = rng.choice([0, 1], size=n_normal, p=[0.97, 0.03])
        transfer_norm = rng.lognormal(mean=3.5, sigma=0.7, size=n_normal)  # ~30-100 MB
        concurrent_norm = rng.choice([1, 2, 3], size=n_normal, p=[0.75, 0.20, 0.05])
        actions_norm = rng.poisson(lam=150, size=n_normal)

    df_normal = pd.DataFrame(
        {
            "hour": hour_norm,
            "day_of_week": day_norm,
            "geo_distance": geo_norm,
            "session_duration": duration_norm,
            "resource_access_count": resources_norm,
            "failed_login_count": failed_logins_norm,
            "data_transfer_mb": transfer_norm,
            "concurrent_sessions": concurrent_norm,
            "action_count": actions_norm,
            "is_privileged": 1 if is_privileged else 0,
            "is_anomaly": 0,
        }
    )

    if n_anomalies == 0:
        return df_normal.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # 2. Generate Anomalous Sessions (attacks, insider threats, compromised credentials)
    anomaly_types = rng.choice(
        [
            "impossible_travel",
            "brute_force",
            "data_exfiltration",
            "off_hours_spike",
            "mass_resource_enumeration",
        ],
        size=n_anomalies,
    )

    # Base anomaly parameters
    hour_anom = rng.uniform(0, 24, size=n_anomalies)
    day_anom = rng.integers(0, 7, size=n_anomalies)
    geo_anom = rng.exponential(scale=20.0, size=n_anomalies)
    duration_anom = rng.uniform(100, 5000, size=n_anomalies)
    resources_anom = rng.integers(10, 50, size=n_anomalies)
    failed_logins_anom = rng.integers(0, 2, size=n_anomalies)
    transfer_anom = rng.uniform(10, 100, size=n_anomalies)
    concurrent_anom = rng.integers(1, 3, size=n_anomalies)
    actions_anom = rng.integers(20, 200, size=n_anomalies)

    for i, atype in enumerate(anomaly_types):
        if atype == "impossible_travel":
            geo_anom[i] = rng.uniform(2500, 12000)  # sudden 3000km+ jump
        elif atype == "brute_force":
            failed_logins_anom[i] = rng.integers(8, 50)
            duration_anom[i] = rng.uniform(30, 180)
        elif atype == "data_exfiltration":
            transfer_anom[i] = rng.uniform(2000, 25000)  # multi-gigabyte transfer
        elif atype == "off_hours_spike":
            hour_anom[i] = rng.choice([2, 3, 4])  # 3 AM
            actions_anom[i] = rng.integers(400, 1500)
        elif atype == "mass_resource_enumeration":
            resources_anom[i] = rng.integers(250, 1000)
            concurrent_anom[i] = rng.integers(5, 15)

    df_anom = pd.DataFrame(
        {
            "hour": hour_anom,
            "day_of_week": day_anom,
            "geo_distance": geo_anom,
            "session_duration": duration_anom,
            "resource_access_count": resources_anom,
            "failed_login_count": failed_logins_anom,
            "data_transfer_mb": transfer_anom,
            "concurrent_sessions": concurrent_anom,
            "action_count": actions_anom,
            "is_privileged": 1 if is_privileged else 0,
            "is_anomaly": 1,
        }
    )

    df_combined = pd.concat([df_normal, df_anom], ignore_index=True)
    return df_combined.sample(frac=1.0, random_state=seed).reset_index(drop=True)

"""Feature Preprocessing, Engineering, and Synthetic Data Generation for IAM Sessions."""

import pickle
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Raw feature names before transformation (plus routing flag is_privileged)
RAW_FEATURE_NAMES: List[str] = [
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
ENGINEERED_FEATURE_NAMES: List[str] = [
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
    - hour (0-23) -> sin_hour, cos_hour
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
    scaler: Optional[StandardScaler] = None,
    fit_scaler: bool = False,
) -> Tuple[np.ndarray, StandardScaler]:
    """Engineers features and normalizes them using StandardScaler."""
    df_engineered = engineer_features(df)

    if fit_scaler or scaler is None:
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(df_engineered)
    else:
        scaled_features = scaler.transform(df_engineered)

    return scaled_features.astype(np.float32), scaler


def preprocess_single_session(
    session: Dict[str, Union[float, int]],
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
    """Generates synthetic IAM user session telemetry data.

    Decision 6: Incorporates distinct parameter distributions for Standard vs Privileged users.
    Decision 10: Includes injected anomaly variants (Credential Stuffing, Lateral Movement, Exfiltration).
    """
    np.random.seed(seed)

    n_anomalies = int(n_samples * anomaly_rate)
    n_normal = n_samples - n_anomalies

    # 1. Normal Distribution Generation
    if is_privileged:
        # Privileged admin users: Working hours, low resource volume, high sensitive actions, rare
        hour = np.clip(np.random.normal(14, 2.5, n_normal), 0, 23).astype(int)
        day_of_week = np.random.choice([0, 1, 2, 3, 4], size=n_normal)  # Weekdays mostly
        geo_distance = np.random.exponential(15.0, size=n_normal)  # Usually fixed office/VPN
        session_duration = np.random.gamma(shape=3.0, scale=30.0, size=n_normal)  # Shorter focused sessions
        resource_access_count = np.random.poisson(lam=12, size=n_normal)
        failed_login_count = np.random.choice([0, 1], p=[0.95, 0.05], size=n_normal)
        data_transfer_mb = np.random.gamma(shape=2.0, scale=15.0, size=n_normal)
        concurrent_sessions = np.random.choice([1, 2], p=[0.9, 0.1], size=n_normal)
        action_count = np.random.poisson(lam=25, size=n_normal)
    else:
        # Standard employees: Broader 9-5 hours, higher browse counts, low failed logins
        hour = np.clip(np.random.normal(12, 3.5, n_normal), 0, 23).astype(int)
        day_of_week = np.random.choice(range(7), p=[0.18, 0.18, 0.18, 0.18, 0.18, 0.05, 0.05], size=n_normal)
        geo_distance = np.random.exponential(45.0, size=n_normal)
        session_duration = np.random.gamma(shape=4.0, scale=60.0, size=n_normal)
        resource_access_count = np.random.poisson(lam=35, size=n_normal)
        failed_login_count = np.random.choice([0, 1, 2], p=[0.92, 0.06, 0.02], size=n_normal)
        data_transfer_mb = np.random.gamma(shape=3.0, scale=40.0, size=n_normal)
        concurrent_sessions = np.random.choice([1, 2, 3], p=[0.85, 0.12, 0.03], size=n_normal)
        action_count = np.random.poisson(lam=60, size=n_normal)

    normal_df = pd.DataFrame({
        "hour": hour,
        "day_of_week": day_of_week,
        "geo_distance": geo_distance,
        "session_duration": session_duration,
        "resource_access_count": resource_access_count,
        "failed_login_count": failed_login_count,
        "data_transfer_mb": data_transfer_mb,
        "concurrent_sessions": concurrent_sessions,
        "action_count": action_count,
        "is_privileged": int(is_privileged),
        "is_anomaly": 0,
        "anomaly_type": "None",
    })

    if n_anomalies == 0:
        return normal_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    # 2. Anomalous Injection Generation
    # Divide anomaly budget across attack archetypes
    n_a1 = n_anomalies // 3
    n_a2 = n_anomalies // 3
    n_a3 = n_anomalies - (n_a1 + n_a2)

    # Archetype 1: Credential Stuffing & Impossible Travel (3 AM, Huge Geo Jump, high failed logins)
    a1_df = pd.DataFrame({
        "hour": np.random.choice([1, 2, 3, 4], size=n_a1),
        "day_of_week": np.random.choice(range(7), size=n_a1),
        "geo_distance": np.random.uniform(4000.0, 12000.0, size=n_a1),
        "session_duration": np.random.uniform(5.0, 30.0, size=n_a1),
        "resource_access_count": np.random.poisson(lam=5, size=n_a1),
        "failed_login_count": np.random.poisson(lam=12, size=n_a1) + 4,
        "data_transfer_mb": np.random.uniform(1.0, 20.0, size=n_a1),
        "concurrent_sessions": np.random.choice([3, 4, 5, 6], size=n_a1),
        "action_count": np.random.poisson(lam=8, size=n_a1),
        "is_privileged": int(is_privileged),
        "is_anomaly": 1,
        "anomaly_type": "CredentialStuffing_ImpossibleTravel",
    })

    # Archetype 2: Data Exfiltration (Massive data transfer, long abnormal duration, high resource sweep)
    a2_df = pd.DataFrame({
        "hour": np.random.choice([0, 1, 22, 23], size=n_a2),
        "day_of_week": np.random.choice(range(7), size=n_a2),
        "geo_distance": np.random.exponential(100.0, size=n_a2),
        "session_duration": np.random.uniform(400.0, 1200.0, size=n_a2),
        "resource_access_count": np.random.poisson(lam=250, size=n_a2),
        "failed_login_count": np.random.choice([0, 1], size=n_a2),
        "data_transfer_mb": np.random.uniform(1500.0, 8000.0, size=n_a2),
        "concurrent_sessions": np.random.choice([1, 2], size=n_a2),
        "action_count": np.random.poisson(lam=400, size=n_a2),
        "is_privileged": int(is_privileged),
        "is_anomaly": 1,
        "anomaly_type": "DataExfiltration",
    })

    # Archetype 3: Lateral Movement & Privilege Abuse (Spike in action count & concurrent bursts)
    a3_df = pd.DataFrame({
        "hour": np.random.choice(range(24), size=n_a3),
        "day_of_week": np.random.choice(range(7), size=n_a3),
        "geo_distance": np.random.exponential(80.0, size=n_a3),
        "session_duration": np.random.uniform(180.0, 600.0, size=n_a3),
        "resource_access_count": np.random.poisson(lam=180, size=n_a3),
        "failed_login_count": np.random.choice([1, 2, 3], size=n_a3),
        "data_transfer_mb": np.random.uniform(200.0, 800.0, size=n_a3),
        "concurrent_sessions": np.random.choice([4, 5, 7, 8], size=n_a3),
        "action_count": np.random.poisson(lam=350, size=n_a3),
        "is_privileged": int(is_privileged),
        "is_anomaly": 1,
        "anomaly_type": "PrivilegeAbuse_LateralMovement",
    })

    full_df = pd.concat([normal_df, a1_df, a2_df, a3_df], ignore_index=True)
    return full_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

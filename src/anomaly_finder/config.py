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

"""Configuration settings, paths, and environment variable overrides."""

import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.getenv("MODELS_DIR", os.path.join(BASE_DIR, "models"))
OUTPUTS_DIR = os.getenv("OUTPUTS_DIR", os.path.join(BASE_DIR, "outputs"))

# Model and Scaler paths
MODEL_STANDARD_PT = os.getenv("MODEL_STANDARD_PT", os.path.join(MODELS_DIR, "model_standard.pt"))
MODEL_PRIVILEGED_PT = os.getenv(
    "MODEL_PRIVILEGED_PT", os.path.join(MODELS_DIR, "model_privileged.pt")
)

MODEL_STANDARD_ONNX = os.getenv(
    "MODEL_STANDARD_ONNX", os.path.join(MODELS_DIR, "model_standard.onnx")
)
MODEL_PRIVILEGED_ONNX = os.getenv(
    "MODEL_PRIVILEGED_ONNX", os.path.join(MODELS_DIR, "model_privileged.onnx")
)

SCALER_STANDARD_PKL = os.getenv(
    "SCALER_STANDARD_PKL", os.path.join(MODELS_DIR, "scaler_standard.pkl")
)
SCALER_PRIVILEGED_PKL = os.getenv(
    "SCALER_PRIVILEGED_PKL", os.path.join(MODELS_DIR, "scaler_privileged.pkl")
)

CONFIG_FILE = os.path.join(MODELS_DIR, "thresholds.json")


def get_default_thresholds() -> dict[str, float]:
    """Loads calibrated thresholds from config file or returns fallback defaults."""
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {
        "threshold_standard": float(os.getenv("THRESHOLD_STANDARD", 0.5)),
        "threshold_privileged": float(os.getenv("THRESHOLD_PRIVILEGED", 0.5)),
    }


def save_thresholds(standard_thresh: float, privileged_thresh: float) -> None:
    """Saves dynamically computed thresholds."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    with open(CONFIG_FILE, "w") as f:
        json.dump(
            {
                "threshold_standard": float(standard_thresh),
                "threshold_privileged": float(privileged_thresh),
            },
            f,
            indent=2,
        )

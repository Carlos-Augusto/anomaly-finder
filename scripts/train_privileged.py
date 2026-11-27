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

"""Dedicated Training Script for Privileged Admin Autoencoder (Decision 6)."""

from anomaly_finder.config import get_default_thresholds, save_thresholds
from anomaly_finder.ml.train import run_training_pipeline


def main():
    print("[*] Starting dedicated training for Privileged User model...")
    model, threshold_priv, history = run_training_pipeline(
        is_privileged=True,
        model_dir="models",
        output_dir="outputs",
        epochs=40,
        n_samples=5000,
    )

    # Update threshold config
    current_thresholds = get_default_thresholds()
    save_thresholds(
        standard_thresh=current_thresholds.get("threshold_standard", 0.5),
        privileged_thresh=threshold_priv,
    )
    print(f"[✓] Privileged model training complete. Threshold: {threshold_priv:.5f}")


if __name__ == "__main__":
    main()

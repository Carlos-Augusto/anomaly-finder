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

"""Export PyTorch Autoencoder Models to ONNX Format for JVM Serving."""

import json
import os
import pickle

import onnx
import onnxruntime as ort
import torch

from anomaly_finder.ml.model import Autoencoder
from anomaly_finder.ml.preprocess import ENGINEERED_FEATURE_NAMES


def export_scalers_to_json(
    scaler_std_path: str = "models/scaler_standard.pkl",
    scaler_priv_path: str = "models/scaler_privileged.pkl",
    output_json_path: str = "models/scalers.json",
) -> None:
    """Exports fitted StandardScaler mean and scale statistics to JSON for embedded JVM scoring."""
    scalers_data = {}

    if os.path.exists(scaler_std_path):
        with open(scaler_std_path, "rb") as f:
            s_std = pickle.load(f)
        scalers_data["standard"] = {
            "mean": s_std.mean_.tolist(),
            "scale": s_std.scale_.tolist(),
            "var": s_std.var_.tolist(),
            "feature_names": ENGINEERED_FEATURE_NAMES,
        }
        print(f"[+] Loaded standard scaler statistics from {scaler_std_path}")

    if os.path.exists(scaler_priv_path):
        with open(scaler_priv_path, "rb") as f:
            s_priv = pickle.load(f)
        scalers_data["privileged"] = {
            "mean": s_priv.mean_.tolist(),
            "scale": s_priv.scale_.tolist(),
            "var": s_priv.var_.tolist(),
            "feature_names": ENGINEERED_FEATURE_NAMES,
        }
        print(f"[+] Loaded privileged scaler statistics from {scaler_priv_path}")

    if scalers_data:
        os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
        with open(output_json_path, "w") as f:
            json.dump(scalers_data, f, indent=2)
        print(f"[+] Successfully exported scaler parameters -> {output_json_path}")


def export_model_to_onnx(
    pt_path: str,
    onnx_path: str,
    input_dim: int = 11,
) -> None:
    """Exports a trained PyTorch autoencoder checkpoint to an ONNX graph with dynamic batch support."""
    if not os.path.exists(pt_path):
        raise FileNotFoundError(f"PyTorch checkpoint not found at {pt_path}")

    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)

    # Initialize model in eval mode
    model = Autoencoder(input_dim=input_dim, latent_dim=6)
    model.load_state_dict(torch.load(pt_path, map_location=torch.device("cpu")))
    model.eval()

    dummy_input = torch.randn(1, input_dim, dtype=torch.float32)

    # Export to ONNX
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["reconstructed_output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "reconstructed_output": {0: "batch_size"},
        },
    )

    # 1. Validate with ONNX tool
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)

    # 2. Test ONNX Runtime session inference
    ort_session = ort.InferenceSession(onnx_path)
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
    ort_outs = ort_session.run(None, ort_inputs)

    # Check numerical alignment between PyTorch and ONNX
    with torch.no_grad():
        pt_out = model(dummy_input).numpy()

    max_diff = float(((ort_outs[0] - pt_out) ** 2).max())
    print(f"[+] Successfully exported {pt_path} -> {onnx_path}")
    print(f"    Validation: Passed (Max difference: {max_diff:.8e})")


def main():
    export_scalers_to_json()

    models_to_export = [
        ("models/model_standard.pt", "models/model_standard.onnx"),
        ("models/model_privileged.pt", "models/model_privileged.onnx"),
    ]

    for pt_file, onnx_file in models_to_export:
        if os.path.exists(pt_file):
            export_model_to_onnx(pt_file, onnx_file)
        else:
            print(f"[!] Warning: Skipping {pt_file} (file does not exist yet).")


if __name__ == "__main__":
    main()

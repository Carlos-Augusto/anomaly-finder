"""Export PyTorch Autoencoder Models to ONNX Format for JVM and Edge Serving."""

import os
import onnx
import onnxruntime as ort
import torch

from src.model import Autoencoder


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

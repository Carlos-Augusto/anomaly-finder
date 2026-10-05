"""Unit tests for configuration path resolution and threshold defaults."""

import os
from pathlib import Path
import pytest

from anomaly_finder.config import (
    BASE_DIR,
    CONFIG_FILE,
    MODELS_DIR,
    OUTPUTS_DIR,
    MODEL_STANDARD_PT,
    MODEL_PRIVILEGED_PT,
    get_default_thresholds,
    save_thresholds,
)


def test_base_dir_resolves_project_root():
    # BASE_DIR should point to the repository root directory containing pyproject / requirements.txt / Dockerfile
    assert os.path.isabs(BASE_DIR)
    assert os.path.exists(os.path.join(BASE_DIR, "Dockerfile"))
    assert os.path.exists(os.path.join(BASE_DIR, "requirements.txt"))


def test_models_and_outputs_dirs_under_base_dir():
    assert MODELS_DIR == os.path.join(BASE_DIR, "models")
    assert OUTPUTS_DIR == os.path.join(BASE_DIR, "outputs")
    assert MODEL_STANDARD_PT == os.path.join(MODELS_DIR, "model_standard.pt")
    assert MODEL_PRIVILEGED_PT == os.path.join(MODELS_DIR, "model_privileged.pt")


def test_thresholds_save_and_load(tmp_path, monkeypatch):
    test_config_file = str(tmp_path / "thresholds.json")
    monkeypatch.setattr("anomaly_finder.config.CONFIG_FILE", test_config_file)
    monkeypatch.setattr("anomaly_finder.config.MODELS_DIR", str(tmp_path))

    save_thresholds(0.1234, 0.5678)
    loaded = get_default_thresholds()

    assert loaded["threshold_standard"] == pytest.approx(0.1234)
    assert loaded["threshold_privileged"] == pytest.approx(0.5678)

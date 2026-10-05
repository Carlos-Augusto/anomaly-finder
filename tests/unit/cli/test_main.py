"""Unit tests for CLI interface."""

import json
from unittest.mock import patch
import pytest

from anomaly_finder.cli.main import parse_args, run_cli


def test_parse_args_defaults():
    with patch("sys.argv", ["anomaly-cli"]):
        args = parse_args()
        assert args.hour == 14.0
        assert args.privileged is False
        assert args.use_onnx is False


def test_parse_args_custom():
    with patch("sys.argv", ["anomaly-cli", "--hour", "3.0", "--privileged", "--json"]):
        args = parse_args()
        assert args.hour == 3.0
        assert args.privileged is True
        assert args.json is True


def test_run_cli_json_output(capsys):
    with patch("sys.argv", ["anomaly-cli", "--hour", "14.0", "--json"]):
        run_cli()
        captured = capsys.readouterr()
        data = json.loads(captured.out)
        assert "is_anomaly" in data
        assert "reconstruction_error" in data
        assert data["model_group"] == "standard"

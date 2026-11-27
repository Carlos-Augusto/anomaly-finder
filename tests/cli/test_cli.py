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

"""Unit tests for Admin CLI interface."""

import json
import sys

from anomaly_finder.cli.cli import run_cli


def test_cli_normal_session(monkeypatch, capsys):
    """Test CLI for normal standard user session with text output."""
    args = [
        "src/anomaly_finder/cli/cli.py",
        "--hour",
        "14",
        "--day",
        "2",
        "--geo-distance",
        "15",
        "--duration",
        "1800",
        "--resources",
        "12",
        "--failed-logins",
        "0",
        "--data-transfer",
        "15",
        "--concurrent-sessions",
        "1",
        "--actions",
        "45",
    ]
    monkeypatch.setattr(sys, "argv", args)
    run_cli()
    captured = capsys.readouterr()
    assert "NORMAL SESSION" in captured.out
    assert "STANDARD" in captured.out


def test_cli_privileged_anomaly_session(monkeypatch, capsys):
    """Test CLI for privileged anomaly session with text output."""
    args = [
        "src/anomaly_finder/cli/cli.py",
        "--privileged",
        "--hour",
        "3",
        "--day",
        "6",
        "--geo-distance",
        "9000",
        "--duration",
        "120",
        "--resources",
        "500",
        "--failed-logins",
        "20",
        "--data-transfer",
        "15000",
        "--actions",
        "800",
    ]
    monkeypatch.setattr(sys, "argv", args)
    run_cli()
    captured = capsys.readouterr()
    assert "ANOMALY DETECTED" in captured.out
    assert "PRIVILEGED" in captured.out


def test_cli_json_output(monkeypatch, capsys):
    """Test CLI JSON output format for both normal and anomaly sessions."""
    # Test normal session JSON output
    normal_args = [
        "src/anomaly_finder/cli/cli.py",
        "--hour",
        "14",
        "--day",
        "2",
        "--geo-distance",
        "15",
        "--duration",
        "1800",
        "--resources",
        "12",
        "--failed-logins",
        "0",
        "--data-transfer",
        "15",
        "--concurrent-sessions",
        "1",
        "--actions",
        "45",
        "--json",
    ]
    monkeypatch.setattr(sys, "argv", normal_args)
    run_cli()
    captured_normal = capsys.readouterr()
    data_normal = json.loads(captured_normal.out)
    assert data_normal["is_anomaly"] is False
    assert data_normal["model_group"] == "standard"
    assert "reconstruction_error" in data_normal
    assert "threshold" in data_normal
    assert "feature_attribution" in data_normal
    assert data_normal["reconstruction_error"] <= data_normal["threshold"]

    # Test privileged anomaly session JSON output
    anomaly_args = [
        "src/anomaly_finder/cli/cli.py",
        "--privileged",
        "--hour",
        "3",
        "--day",
        "6",
        "--geo-distance",
        "9000",
        "--duration",
        "120",
        "--resources",
        "500",
        "--failed-logins",
        "20",
        "--data-transfer",
        "15000",
        "--actions",
        "800",
        "--json",
    ]
    monkeypatch.setattr(sys, "argv", anomaly_args)
    run_cli()
    captured_anom = capsys.readouterr()
    data_anom = json.loads(captured_anom.out)
    assert data_anom["is_anomaly"] is True
    assert data_anom["model_group"] == "privileged"
    assert "reconstruction_error" in data_anom
    assert "threshold" in data_anom
    assert "feature_attribution" in data_anom
    assert data_anom["reconstruction_error"] > data_anom["threshold"]

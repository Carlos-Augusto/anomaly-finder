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

"""Admin CLI for User Session Anomaly Detection."""

import argparse
import json
import os
import sys

# Ensure src directory is on sys.path when invoked directly as a script
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from anomaly_finder.config import (
    MODEL_PRIVILEGED_PT,
    MODEL_STANDARD_PT,
    SCALER_PRIVILEGED_PKL,
    SCALER_STANDARD_PKL,
    get_default_thresholds,
)
from anomaly_finder.ml.inference import AnomalyDetector


def parse_args():
    parser = argparse.ArgumentParser(description="User Session Anomaly Detection CLI")
    parser.add_argument("--hour", type=float, default=14.0, help="Hour of the day (0 <= hour < 24)")
    parser.add_argument("--day", type=float, default=2.0, help="Day of the week (0=Mon, 6=Sun)")
    parser.add_argument(
        "--geo-distance", type=float, default=15.0, help="Geolocation distance in km"
    )
    parser.add_argument(
        "--duration", type=float, default=1800.0, help="Session duration in seconds"
    )
    parser.add_argument("--resources", type=float, default=12.0, help="Resource access count")
    parser.add_argument(
        "--failed-logins", type=float, default=0.0, help="Failed login attempts count"
    )
    parser.add_argument("--data-transfer", type=float, default=15.0, help="Data transfer in MB")
    parser.add_argument(
        "--concurrent-sessions", type=float, default=1.0, help="Number of concurrent sessions"
    )
    parser.add_argument("--actions", type=float, default=45.0, help="Action count during session")
    parser.add_argument(
        "--privileged", action="store_true", help="Flag indicating user is privileged/admin"
    )
    parser.add_argument(
        "--use-onnx", action="store_true", help="Use ONNX Runtime instead of PyTorch"
    )
    parser.add_argument("--json", action="store_true", help="Output results formatted as JSON")
    return parser.parse_args()


def run_cli():
    args = parse_args()
    thresholds = get_default_thresholds()

    detector = AnomalyDetector(
        model_standard_path="models/model_standard.onnx" if args.use_onnx else MODEL_STANDARD_PT,
        scaler_standard_path=SCALER_STANDARD_PKL,
        threshold_standard=thresholds.get("threshold_standard", 0.5),
        model_privileged_path="models/model_privileged.onnx"
        if args.use_onnx
        else MODEL_PRIVILEGED_PT,
        scaler_privileged_path=SCALER_PRIVILEGED_PKL,
        threshold_privileged=thresholds.get("threshold_privileged", 0.5),
        use_onnx=args.use_onnx,
    )

    session_data = {
        "hour": args.hour,
        "day_of_week": args.day,
        "geo_distance": args.geo_distance,
        "session_duration": args.duration,
        "resource_access_count": args.resources,
        "failed_login_count": args.failed_logins,
        "data_transfer_mb": args.data_transfer,
        "concurrent_sessions": args.concurrent_sessions,
        "action_count": args.actions,
        "is_privileged": 1 if args.privileged else 0,
    }

    result = detector.score_session(session_data)

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("\n==========================================")
    print("      USER SESSION ANOMALY REPORT         ")
    print("==========================================")
    print(f"User Privilege Group  : {result['model_group'].upper()}")
    print(f"Reconstruction Error  : {result['reconstruction_error']:.6f}")
    print(f"Dynamic 99% Threshold : {result['threshold']:.6f}")
    print(
        f"Anomaly Verdict       : {'🚨 ANOMALY DETECTED' if result['is_anomaly'] else '✅ NORMAL SESSION'}"
    )
    print("------------------------------------------")
    print("Per-Feature Reconstruction Error Breakdown:")
    for feature, error in result["feature_attribution"].items():
        bar = "█" * min(30, int(error * 10))
        print(f"  - {feature:<22} : {error:.6f} {bar}")
    print("==========================================\n")


if __name__ == "__main__":
    run_cli()

"""Unit and HTTP integration tests for the Starlette ASGI backend bridge (web_server.py)."""

from __future__ import annotations

import json
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd
import pytest

from src.data_generator import generate_gps_data
from web_server import run_simulated_dashboard

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _find_free_port() -> int:
    """Bind an ephemeral socket on localhost to obtain an unused TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _http_json(
    url: str,
    method: str = "GET",
    payload: dict | None = None,
) -> tuple[int, dict]:
    """Send a JSON HTTP request and return (status_code, parsed_json)."""
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


@pytest.fixture(scope="module")
def live_api_url():
    """Start uvicorn web_server:app on an ephemeral localhost port for HTTP tests."""
    port = _find_free_port()
    base_url = f"http://127.0.0.1:{port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "web_server:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        for _ in range(50):
            if proc.poll() is not None:
                out = proc.stdout.read().decode("utf-8", errors="replace") if proc.stdout else ""
                raise RuntimeError(f"uvicorn exited early ({proc.returncode}): {out}")
            try:
                status, body = _http_json(f"{base_url}/api/health")
                if status == 200 and body.get("status") == "ok":
                    break
            except Exception:
                time.sleep(0.25)
        else:
            raise RuntimeError("Timed out waiting for web_server uvicorn health endpoint.")
        yield base_url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.mark.parametrize(
    "scenario,expected_risk",
    [
        ("normal", "Low Risk"),
        ("teleportation", "High Risk"),
        ("drift", "High Risk"),
        ("sensor_mismatch", "High Risk"),
    ],
)
def test_run_simulated_dashboard_scenarios_and_strict_json(
    scenario: str, expected_risk: str
) -> None:
    """Verify payload structure, Row 0 UNSCORED, labels, and strict NaN-free JSON."""
    payload = run_simulated_dashboard(scenario=scenario, num_points=60, seed=42)

    # Strict JSON compliance (must raise if any NaN/Inf slipped through)
    serialized = json.dumps(payload, allow_nan=False)
    assert len(serialized) > 100

    assert payload["meta"]["system_status"] == "System Online"
    assert payload["meta"]["monitoring_mode"] == "Simulated Monitoring"
    assert payload["meta"]["data_source"] == "SIMULATED"
    assert payload["meta"]["is_simulated"] is True

    kpis = payload["kpis"]
    assert 0.0 <= kpis["anomaly_risk_score"] <= 100.0
    assert kpis["anomaly_risk_level"] == expected_risk
    assert kpis["unscored_rows"] == 1
    assert kpis["scored_rows"] == 59

    # Row 0 must remain explicitly UNSCORED (never silently normal)
    row0 = payload["map"]["points"][0]
    assert row0["is_scored"] is False
    assert row0["risk_level"] == "UNSCORED"
    assert row0["ml_prediction"] == 0
    assert row0["rule_alert"] is None
    assert row0["ml_anomaly"] is None

    # Normal baseline route exists and matches point count
    assert len(payload["map"]["baseline_route"]) == 60
    assert len(payload["map"]["reported_route"]) == 60


def test_http_health_root_and_dashboard_endpoints(live_api_url: str) -> None:
    """Verify GET / (HUD frontend), /styles.css, /app.js, /api/health, and /api/dashboard."""
    with urllib.request.urlopen(f"{live_api_url}/", timeout=10) as resp:
        assert resp.status == 200
        assert "text/html" in (resp.headers.get("content-type") or "")
        html_text = resp.read().decode("utf-8")
        assert "GPS Guardian AI" in html_text
        assert "Anomaly Risk Score" in html_text
        assert "Simulated Monitoring" in html_text
        assert "Detection Probability" not in html_text

    for asset_path, expected_ct in (
        ("/styles.css", "text/css"),
        ("/app.js", "javascript"),
    ):
        with urllib.request.urlopen(f"{live_api_url}{asset_path}", timeout=10) as resp:
            assert resp.status == 200
            assert expected_ct in (resp.headers.get("content-type") or "")

    status_health, health_body = _http_json(f"{live_api_url}/api/health")
    assert status_health == 200
    assert health_body["system_status"] == "System Online"
    assert health_body["monitoring_mode"] == "Simulated Monitoring"

    status_dash, dash_body = _http_json(
        f"{live_api_url}/api/dashboard?scenario=teleportation&num_points=60&seed=42"
    )
    assert status_dash == 200
    assert dash_body["kpis"]["gps_status"] == "Spoofed"
    assert dash_body["threat_banner"]["active"] is True
    assert dash_body["threat_banner"]["headline"] == "Possible GPS Spoofing Detected!"

    # Invalid scenario or invalid num_points returns HTTP 400
    bad_status, bad_body = _http_json(
        f"{live_api_url}/api/dashboard?scenario=invalid_mode&num_points=60"
    )
    assert bad_status == 400
    assert "error" in bad_body


def test_http_simulate_with_custom_thresholds(live_api_url: str) -> None:
    """Verify POST /api/simulate applies RuleThresholds overrides cleanly."""
    status, body = _http_json(
        f"{live_api_url}/api/simulate",
        method="POST",
        payload={
            "scenario": "normal",
            "num_points": 40,
            "seed": 7,
            "thresholds": {"max_step_distance_m": 5.0, "max_gps_speed_mps": 5.0},
        },
    )
    assert status == 200
    assert body["kpis"]["rule_alert_count"] > 0
    assert body["thresholds"]["max_step_distance_m"] == 5.0

    # Invalid negative threshold returns HTTP 400
    bad_status, bad_body = _http_json(
        f"{live_api_url}/api/simulate",
        method="POST",
        payload={"scenario": "normal", "thresholds": {"max_step_distance_m": -10}},
    )
    assert bad_status == 400
    assert "error" in bad_body


def test_http_upload_valid_gps_only_and_invalid_csvs(live_api_url: str) -> None:
    """Verify POST /api/upload handles valid GPS-only CSVs and rejects invalid CSVs."""
    # Valid GPS-only CSV (external telemetry without IMU columns)
    gps_only = generate_gps_data(num_points=30, scenario="normal", seed=9)[
        ["timestamp", "latitude", "longitude", "altitude", "speed", "heading"]
    ]
    status, body = _http_json(
        f"{live_api_url}/api/upload",
        method="POST",
        payload={"filename": "external_drive.csv", "csv_text": gps_only.to_csv(index=False)},
    )
    assert status == 200
    assert body["meta"]["data_source"] == "UPLOADED_CSV"
    assert body["meta"]["is_simulated"] is False
    assert body["meta"]["used_gps_only_model"] is True
    assert body["kpis"]["total_rows"] == 30

    # Missing required columns -> HTTP 400
    bad_df = pd.DataFrame({"timestamp": ["2026-01-15T09:00:00Z"], "latitude": [37.77]})
    bad_status, bad_body = _http_json(
        f"{live_api_url}/api/upload",
        method="POST",
        payload={"filename": "bad.csv", "csv_text": bad_df.to_csv(index=False)},
    )
    assert bad_status == 400
    assert "Invalid CSV" in bad_body["error"]

    # Empty CSV -> HTTP 400
    empty_status, empty_body = _http_json(
        f"{live_api_url}/api/upload",
        method="POST",
        payload={"filename": "empty.csv", "csv_text": ""},
    )
    assert empty_status == 400
    assert "Invalid CSV" in empty_body["error"]


def test_http_scenarios_summary_and_csv_export(live_api_url: str) -> None:
    """Verify GET /api/scenarios/summary and /api/export/csv endpoints."""
    status, summary = _http_json(
        f"{live_api_url}/api/scenarios/summary?num_points=50&seed=42"
    )
    assert status == 200
    assert len(summary["overall_metrics"]) == 3
    assert len(summary["scenario_metrics"]) == 12
    assert len(summary["overall_confusion_matrices"]) == 3

    with urllib.request.urlopen(
        f"{live_api_url}/api/export/csv?scenario=drift&num_points=30&seed=5&kind=detected",
        timeout=15,
    ) as resp:
        assert resp.status == 200
        csv_text = resp.read().decode("utf-8")
        assert "rule_alert" in csv_text
        assert "ml_anomaly_score" in csv_text
        assert "SIMULATED" in csv_text
